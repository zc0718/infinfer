/*!
 * @ingroup group_api
 * @file
 * @brief [en] The Python bindings: the graph object, its three legs, and the training loop, exposed
 *            so a host can drive them with numpy.
 * @brief [zh] Python 绑定：图对象、它的三条腿，以及训练循环，暴露出来让宿主用 numpy 驱动它们。
 * @since 0.1.0
 *
 * @note [en] This module is **off by default** (`metadata.json.enable_python_bindings`) and skipped
 *            under cross-compilation, because a pybind11 module needs a host CPython to build and
 *            import. Nothing here is part of the C ABI: the header a C consumer includes is
 *            `infinfer/infinfer.h`, and this file only *calls* it.
 * @note [zh] 本模块**默认关闭**（`metadata.json.enable_python_bindings`），交叉编译时自动跳过，因为
 *            pybind11 模块需要宿主 CPython 才能构建与导入。这里没有任何东西属于 C ABI：C 消费者
 *            include 的是 `infinfer/infinfer.h`，本文件只是**调用**它。
 *
 * @note [en] The array accessors are zero-copy views over the legs the graph allocated: the same
 *            bytes the C API hands out. That is what lets a Python loop stand in for a C one -- a
 *            numpy write into `slot(i)` is a write into the leg, not a copy that has to be pushed
 *            back.
 * @note [zh] 数组访问是对图已分配的那些腿的**零拷贝视图**，与 C API 交出的字节相同。这正是 Python
 *            循环能替代 C 循环的原因——往 `slot(i)` 里写 numpy 数据就是写进那条腿，而不是一份还要
 *            推回去的副本。
 */

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <cstdint>
#include <cstring>
#include <deque>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <memory>
#include <string>
#include <vector>

#include <infinfer/infinfer.h>

namespace py = pybind11;

namespace {

/*!
 * @brief [en] A status code as the name a reader can search for.
 * @brief [zh] 把状态码换成读者能检索的名字。
 * @since 0.1.0
 */
const char* status_name(infr_status status) {
    switch (status) {
    case INFR_OK:
        return "INFR_OK";
    case INFR_ERR_INVALID_ARGUMENT:
        return "INFR_ERR_INVALID_ARGUMENT";
    case INFR_ERR_UNSUPPORTED:
        return "INFR_ERR_UNSUPPORTED";
    case INFR_ERR_BUFFER_TOO_SMALL:
        return "INFR_ERR_BUFFER_TOO_SMALL";
    case INFR_ERR_NOT_IMPLEMENTED:
        return "INFR_ERR_NOT_IMPLEMENTED";
    default:
        return "INFR_ERR_UNKNOWN";
    }
}

/*!
 * @brief [en] One graph plus the storage its tables and legs point into.
 * @brief [zh] 一张图，以及它的表与腿所指向的存储。
 * @since 0.1.0
 *
 * @note [en] The edge arrays live in `std::unique_ptr` blocks allocated once in the constructor:
 *            `infr_graph_node::inputs` is a raw pointer, so those arrays must not move after
 *            `infr_graph_init`. A `std::vector<std::vector<uint32_t>>` would have been shorter and
 *            wrong the moment it reallocated.
 * @note [zh] 边数组放在构造函数里一次分配的 `std::unique_ptr` 块中：`infr_graph_node::inputs` 是裸
 *            指针，所以这些数组在 `infr_graph_init` 之后不能搬动。用
 *            `std::vector<std::vector<uint32_t>>` 更短，而它一旦重新分配就是错的。
 */
/*!
 * @brief [en] Everything the graph's tables and legs point into, behind a `shared_ptr`.
 * @brief [zh] 图的表与腿所指向的全部存储，放在一个 `shared_ptr` 后面。
 * @since 0.1.0
 *
 * @note [en] The arrays a caller gets are views, and a view has to stay valid even if the `Graph`
 *            is dropped first -- so the buffers are owned by this block and each numpy array carries
 *            a capsule that keeps the block alive. `py::cast(this)` would have been shorter and
 *            instantiates `Graph`'s copy constructor, which a class holding `unique_ptr`s cannot
 *            have.
 * @note [zh] 调用方拿到的是视图，而视图要在 `Graph` 先被回收时仍然有效——所以缓冲区归这个块所有，
 *            每个 numpy 数组都带一个胶囊维持它。`py::cast(this)` 更短，它会实例化 `Graph` 的拷贝
 *            构造函数，而持有 `unique_ptr` 的类不可能有那个构造函数。
 */
struct Storage {
    std::vector<infr_graph_slot> slots;
    std::vector<infr_graph_node> nodes;
    std::deque<std::string> op_names;
    std::vector<std::unique_ptr<std::uint32_t[]>> edges;
    std::vector<unsigned char> retain;
    std::vector<unsigned char> persist;
    std::vector<unsigned char> scratch;
};

/* Module-level functions have no `Graph` instance, so `Graph::check` is out of reach there; this is
 * the same idea as a free function. Two spellings of "turn a status into an exception" is one too
 * many, but the alternative -- making every module-level call pass a Graph it does not have -- is
 * worse.
 *
 * 模块级函数没有 `Graph` 实例，够不着 `Graph::check`；这个自由函数就是同一件事的另一种写法。
 * "把状态变成异常"写两遍已经多了一套，但另一条路——让每个模块级调用都传一个它没有的 Graph——
 * 更糟。 */
void require(infr_status status) {
    if (status != INFR_OK) {
        throw std::runtime_error(status_name(status));
    }
}

class Graph {
public:
    Graph(py::sequence slots, py::sequence nodes, const std::string& mode, std::size_t workspace_bytes,
          std::size_t activation_bytes, std::size_t state_bytes)
        : store_(std::make_shared<Storage>()) {
        auto& retain_ = store_->retain;
        auto& persist_ = store_->persist;
        auto& scratch_ = store_->scratch;
        retain_.assign(activation_bytes, 0U);
        persist_.assign(state_bytes, 0U);
        scratch_.assign(workspace_bytes, 0U);
        auto& slots_ = store_->slots;
        slots_.reserve(py::len(slots));
        for (const py::handle slot : slots) {
            const py::dict entry = py::cast<py::dict>(slot);
            infr_graph_slot row{};
            row.elem_count = py::cast<std::uint32_t>(entry["elem_count"]);
            row.rows = entry.contains("rows") ? py::cast<std::uint32_t>(entry["rows"]) : 1U;
            row.cols = entry.contains("cols") ? py::cast<std::uint32_t>(entry["cols"]) : row.elem_count;
            row.is_parameter =
                entry.contains("is_parameter") ? py::cast<std::uint32_t>(entry["is_parameter"]) : 0U;
            /* dtype, quantisation and shape are optional so that the four-key spelling this
             * module shipped with keeps working -- but they are read when present, because a slot
             * built from a blob is only faithful if its int8 payload is still called int8. A
             * loader that dropped these three would silently feed quantised weights to a
             * floating-point kernel, which answers plausible garbage.
             *
             * dtype、量化与形状是可选的，好让本模块原有的四键写法继续成立——但**给了就读**，
             * 因为从一个 blob 建出来的槽只有把 int8 载荷仍然叫 int8 才算忠实。丢掉这三样的加载器
             * 会把量化权重喂给浮点内核，而它答出来的是看起来很合理的垃圾。 */
            if (entry.contains("dtype")) {
                row.dtype = static_cast<infr_dtype>(py::cast<int>(entry["dtype"]));
            }
            if (entry.contains("quant")) {
                const py::dict quant = py::cast<py::dict>(entry["quant"]);
                row.quant.kind =
                    static_cast<infr_quant_kind>(py::cast<int>(quant["kind"]));
                row.quant.scale = py::cast<float>(quant["scale"]);
                row.quant.zero_point = py::cast<std::int32_t>(quant["zero_point"]);
            }
            if (entry.contains("shape")) {
                const py::dict shape = py::cast<py::dict>(entry["shape"]);
                row.shape.rank = py::cast<std::uint8_t>(shape["rank"]);
                row.shape.elem_count = py::cast<std::uint32_t>(shape["elem_count"]);
                const auto dims = py::cast<std::vector<std::uint32_t>>(shape["dims"]);
                for (std::size_t axis = 0; (axis < dims.size()) && (axis < INFR_TENSOR_MAX_RANK); ++axis) {
                    row.shape.dims[axis] = dims[axis];
                }
            }
            slots_.push_back(row);
        }
        auto& nodes_ = store_->nodes;
        auto& op_names_ = store_->op_names;
        auto& edges_ = store_->edges;
        nodes_.reserve(py::len(nodes));
        for (const py::handle node : nodes) {
            const py::dict entry = py::cast<py::dict>(node);
            const auto inputs = py::cast<std::vector<std::uint32_t>>(entry["inputs"]);
            const auto outputs = py::cast<std::vector<std::uint32_t>>(entry["outputs"]);
            auto block = std::make_unique<std::uint32_t[]>(inputs.size() + outputs.size());
            std::memcpy(block.get(), inputs.data(), inputs.size() * sizeof(std::uint32_t));
            std::memcpy(block.get() + inputs.size(), outputs.data(), outputs.size() * sizeof(std::uint32_t));
            infr_graph_node row{};
            /* `op_names_` is a deque, so the `c_str()` pointers handed to the nodes stay valid as it
             * grows; a `vector<string>` would dangle on the first reallocation.
             *
             * `op_names_` 是 deque，节点拿到的 `c_str()` 指针随它增长保持不变；`vector<string>` 会在
             * 第一次重新分配时悬空。 */
            op_names_.emplace_back(py::cast<std::string>(entry["op"]));
            row.op = op_names_.back().c_str();
            row.inputs = block.get();
            row.input_count = static_cast<std::uint32_t>(inputs.size());
            row.outputs = block.get() + inputs.size();
            row.output_count = static_cast<std::uint32_t>(outputs.size());
            edges_.push_back(std::move(block));
            nodes_.push_back(row);
        }
        const infr_graph_mode parsed = parse_mode(mode);
        infr_workspace workspace{};
        infr_activation_region activation{};
        infr_state_region state{};
        const bool retains = parsed != INFR_GRAPH_EVAL;
        /* The persist leg is a property of having parameters, not of the mode: a frozen encoder is
         * an `EVAL` graph **with** parameters, and a graph that owns parameters without a persist
         * leg is refused. Wiring the state leg only for the training modes made the first encoder
         * this module ever built fail init with INVALID_ARGUMENT.
         *
         * 持久腿取决于"有没有参数"，而不是模式：冻结 encoder 就是一张**带参数**的 `EVAL` 图，
         * 而有参数却没有持久腿的图会被拒绝。只在训练模式里接持久腿，让本模块搭的第一张 encoder
         * 在 init 就吃到 INVALID_ARGUMENT。 */
        const bool persists = state_bytes > 0U;
        if (retains) {
            check(infr_activation_init(&activation, retain_.data(), retain_.size()));
        } else {
            check(infr_workspace_init(&workspace, scratch_.data(), scratch_.size()));
        }
        if (persists) {
            check(infr_state_init(&state, persist_.data(), persist_.size()));
        }
        check(infr_graph_init(&graph_, parsed, slots_.data(), static_cast<std::uint32_t>(slots_.size()),
                              nodes_.data(), static_cast<std::uint32_t>(nodes_.size()), retains ? nullptr : &workspace,
                              retains ? &activation : nullptr, persists ? &state : nullptr));
        if (persists) {
            check(infr_state_seal(&state));
        }
        workspace_ = workspace;
        activation_ = activation;
        state_ = state;
        mode_ = mode;
    }

    /* The C enum is not a registered Python type, and registering one would invent a second
     * spelling of codes the C API already defines; an `int` plus `status_name` keeps one
     * vocabulary. Returning the enum made the first enabled build fail at the very first call.
     *
     * C 的枚举不是注册过的 Python 类型，而给它注册一个等于给 C API 已定义的码再发明一套拼写；
     * `int` 加 `status_name` 保持单一词汇。直接返回枚举会让第一个被打开的构建在第一次调用就失败。 */
    /* The loader is the one caller that needs the object itself rather than a view: it puts a
     * blob's payloads where `infr_graph_slot_data` points, and that call wants `infr_graph *`.
     * 加载器是唯一需要对象本身、而不是视图的调用方：它要把 blob 的载荷放到
     * `infr_graph_slot_data` 指的位置，而那个调用要的是 `infr_graph *`。 */
    infr_graph *graph() { return &graph_; }
    const Storage &storage() const { return *store_; }

    /* Put a blob's payloads where `infr_graph_slot_data` points. Returns how many slots were
     * filled, or throws -- a partial copy would leave the graph reading zeros, and zeros are a
     * perfectly valid tensor, so silence here is the one failure mode worth an exception.
     *
     * 把 blob 的载荷放到 `infr_graph_slot_data` 指的位置。返回填了几个槽，或者抛异常——只拷一半
     * 会让图读到零，而零是完全合法的张量，所以这里"沉默"正是最该抛异常的那种失败。 */
    std::int32_t load_constants(const std::string &image) {
        infr_blob_graph blob{};
        require(infr_blob_graph_open(image.data(), static_cast<std::uint32_t>(image.size()), &blob));
        const std::int32_t copied = infr_blob_graph_constants(&blob, &graph_);
        if (copied < 0) {
            throw std::runtime_error(status_name(static_cast<infr_status>(copied)));
        }
        return copied;
    }

    int forward() { return static_cast<int>(infr_graph_forward(&graph_)); }
    int backward() { return static_cast<int>(infr_graph_backward(&graph_)); }
    int step(float learning_rate) { return static_cast<int>(infr_graph_step(&graph_, learning_rate)); }

    /**
     * @brief [en] A read-write numpy view of one slot's values.
     * @brief [zh] 某个槽的值的可读写 numpy 视图。
     */
    py::array slot(std::uint32_t index) { return view(infr_graph_slot_data(&graph_, index), store_->slots.at(index)); }

    /**
     * @brief [en] A read-write numpy view of one slot's gradient.
     * @brief [zh] 某个槽的梯度的可读写 numpy 视图。
     */
    py::array grad(std::uint32_t index) { return view(infr_graph_grad_data(&graph_, index), store_->slots.at(index)); }

    /**
     * @brief [en] What each leg used, in bytes: the numbers the budget table carries.
     * @brief [zh] 每条腿用掉多少字节：预算表携带的那些数字。
     */
    py::dict legs() const {
        py::dict out;
        out["persist"] = infr_state_used(&state_);
        out["retain"] = infr_activation_used(&activation_);
        out["workspace"] = infr_workspace_used(&workspace_);
        return out;
    }

    [[nodiscard]] const std::string& mode() const { return mode_; }

private:
    static infr_graph_mode parse_mode(const std::string& mode) {
        if (mode == "EVAL") {
            return INFR_GRAPH_EVAL;
        }
        if (mode == "GRAD") {
            return INFR_GRAPH_GRAD;
        }
        if (mode == "STEP") {
            return INFR_GRAPH_STEP;
        }
        throw py::value_error("mode must be EVAL, GRAD or STEP");
    }

    static void check(infr_status status) {
        if (status != INFR_OK) {
            throw py::value_error(std::string("infinfer returned ") + status_name(status));
        }
    }

    py::array view(void* data, const infr_graph_slot& slot) {
        if (data == nullptr) {
            throw py::value_error("this slot has no buffer in this mode");
        }
        const auto* hold = new std::shared_ptr<Storage>(store_);
        py::capsule base(hold, [](void* owned) { delete static_cast<std::shared_ptr<Storage>*>(owned); });
        return py::array_t<float>({static_cast<py::ssize_t>(slot.elem_count)}, {static_cast<py::ssize_t>(sizeof(float))},
                                  static_cast<const float*>(data), base);
    }

    std::shared_ptr<Storage> store_;
    infr_workspace workspace_{};
    infr_activation_region activation_{};
    infr_state_region state_{};
    infr_graph graph_{};
    std::string mode_;
};

} // namespace

PYBIND11_MODULE(infinfer_python, m) {
    /* Module name and CMake's `${LIB_NAME}_python` output name have to agree: the init symbol this
     * macro emits is the only name the import machinery looks for, and the template's `fcpp_python`
     * would have made an enabled build fail at *import* rather than at link -- which is why this
     * page stayed a stub for as long as it did.
     *
     * 模块名必须与 CMake 的 `${LIB_NAME}_python` 输出名一致：本宏发出的初始化符号是导入机制唯一会找
     * 的名字，模板留下的 `fcpp_python` 会让"打开开关"的构建在**导入**时失败而不是链接时——这也是这
     * 一页当了这么久桩的原因。 */
    m.doc() = "Drive the infinfer graph object from Python: legs, slots, and the training loop.";
    m.attr("__version__") = "0.3.0";

    m.def(
        "kernel_init", []() { return static_cast<int>(infr_kernel_init()); }, "Register every kernel this build has");
    m.def(
        "kernel_register_grad", []() { return static_cast<int>(infr_kernel_register_grad()); },
        "Register the reverse bodies (the training entry point does this on its first pass)");
    m.def(
        "status_name", [](int status) { return status_name(static_cast<infr_status>(status)); }, py::arg("status"),
        "A status code as a searchable name");

    m.def(
        "load",
        [](const std::string &path, const std::string &mode) -> std::unique_ptr<Graph> {
            std::ifstream stream(path, std::ios::binary);
            if (!stream.good()) {
                throw pybind11::value_error("cannot open " + path);
            }
            const std::string bytes((std::istreambuf_iterator<char>(stream)),
                                    std::istreambuf_iterator<char>());
            infr_blob_graph blob{};
            require(infr_blob_graph_open(bytes.data(), static_cast<std::uint32_t>(bytes.size()), &blob));

            /* Legs are sized from the blob rather than guessed: a slot with no payload is written
             * by the graph, so the bytes those slots need are exactly the activation/workspace
             * high-water mark, and the slots flagged persistent are the state. A caller in a tight
             * memory budget can still build a `Graph` by hand and use `copy_constants`.
             *
             * 腿按 blob 自己的信息定尺而不是猜：没有载荷的槽由图写入，于是这些槽需要的字节正好是
             * 激活/工作区的高水位；带持久标志的槽就是状态。内存紧的调用方仍可手搭 `Graph` 再用
             * `copy_constants`。 */
            std::size_t activation_bytes = 0;
            std::size_t state_bytes = 0;
            std::size_t parameter_bytes = 0;
            for (std::uint32_t i = 0; i < blob.slot_count; ++i) {
                infr_blob_slot slot{};
                require(infr_blob_graph_slot(&blob, i, &slot));
                if (slot.byte_len != 0U) {
                    /* A slot with a payload is a parameter, and a graph that owns parameters with
                     * no persist leg is refused -- `infr_graph_init` answers INVALID_ARGUMENT, which
                     * is exactly what loading every real model did before this counter existed.
                     * The persist leg has to be at least as large as the parameters it holds.
                     *
                     * 有载荷的槽就是参数，而有参数却没有持久腿的图会被拒绝——`infr_graph_init` 答
                     * INVALID_ARGUMENT，这正是这个计数器出现之前、加载每一个真实模型时的现象。
                     * 持久腿至少要装得下它持有的参数。 */
                    parameter_bytes += slot.byte_len;
                    continue;
                }
                std::size_t elements = 1U;
                for (std::uint32_t axis = 0; axis < slot.rank; ++axis) {
                    elements *= slot.dims[axis];
                }
                const std::size_t width = slot.dtype == INFR_DTYPE_I8 ? 1U : 4U;
                if ((slot.flags & 1U) != 0U) {
                    state_bytes += elements * width;
                } else {
                    activation_bytes += elements * width;
                }
            }
            if (activation_bytes == 0U) {
                activation_bytes = 64U;
            }

            py::list slot_list;
            for (std::uint32_t i = 0; i < blob.slot_count; ++i) {
                infr_blob_slot slot{};
                require(infr_blob_graph_slot(&blob, i, &slot));
                /* Per-channel scales cannot travel through `infr_quant`: that record has a kind, a
                 * scale and a zero point, and no table. Refusing here rather than dropping the
                 * kind is the difference between "this image needs a path we do not have" and a
                 * graph that runs with one scale for a tensor that was quantised per row -- which
                 * answers plausible garbage. The C API does carry the table
                 * (`infr_blob_slot::channel_scales`), so a caller with that path can use it.
                 *
                 * 逐通道 scale 走不了 `infr_quant`：那条记录只有种类、一个 scale 和一个零点，没有表。
                 * 在这里拒绝、而不是把种类丢掉，区别在于"这张映像需要一条我们还给不出的路径"和
                 * "一个按行量化的张量用同一个 scale 跑起来"——后者答出来的是看起来很合理的垃圾。
                 * C API 那边带着表（`infr_blob_slot::channel_scales`），有那条路径的调用方可以用。 */
                if (slot.quant_kind == INFR_QUANT_PER_CHANNEL) {
                    throw std::runtime_error(
                        "infinfer: slot '" + std::string(slot.name) +
                        "' is quantised per channel, and the graph ABI has no channel table; "
                        "use the C API (infr_blob_graph_slot) for this image");
                }
                py::dict entry;
                std::size_t elements = 1U;
                py::list dims;
                for (std::uint32_t axis = 0; axis < slot.rank; ++axis) {
                    elements *= slot.dims[axis];
                    dims.append(slot.dims[axis]);
                }
                /* A rank with a zero in it multiplies to zero, and `infr_graph_init` refuses a slot
                 * whose element count is zero -- so such a slot has to borrow its size from the
                 * payload instead. That is the difference between "the dims were not written" and
                 * "this slot is empty", and the file cannot tell them apart by the dims alone.
                 *
                 * 某一维为 0 会让乘积为 0，而 `infr_graph_init` 拒收元素数为零的槽——所以这种槽
                 * 必须从载荷借一个大小。这是"维度没写"与"这个槽是空的"之间的区别，而文件光看维度
                 * 分不出这两件事。 */
                if (elements == 0U) {
                    elements = slot.byte_len == 0U ? 1U : slot.byte_len;
                }
                entry["name"] = py::str(slot.name);
                entry["elem_count"] = elements;
                entry["rows"] = slot.rank >= 2U ? slot.dims[0] : 1U;
                entry["cols"] = slot.rank >= 2U ? slot.dims[1] : elements;
                entry["is_parameter"] = slot.byte_len == 0U ? 0U : 1U;
                entry["dtype"] = static_cast<int>(slot.dtype);
                py::dict quant;
                quant["kind"] = static_cast<int>(slot.quant_kind);
                quant["scale"] = slot.scale;
                quant["zero_point"] = slot.zero_point;
                entry["quant"] = quant;
                py::dict shape;
                shape["rank"] = slot.rank;
                shape["elem_count"] = elements;
                shape["dims"] = dims;
                entry["shape"] = shape;
                slot_list.append(entry);
            }

            py::list node_list;
            for (std::uint32_t i = 0; i < blob.node_count; ++i) {
                infr_blob_node node{};
                require(infr_blob_graph_node(&blob, i, &node));
                py::dict entry;
                entry["op"] = py::str(node.op);
                py::list ins;
                for (std::uint32_t k = 0; k < node.input_count; ++k) {
                    ins.append(node.inputs[k]);
                }
                py::list outs;
                for (std::uint32_t k = 0; k < node.output_count; ++k) {
                    outs.append(node.outputs[k]);
                }
                entry["inputs"] = ins;
                entry["outputs"] = outs;
                node_list.append(entry);
            }

            /* The same byte count feeds **both** leg sizes: `Graph`'s constructor wires the
             * workspace leg for `EVAL` and the activation leg for the training modes, and only one
             * of them is initialised -- so a zero in the other slot is harmless, while a zero in
             * the one that *is* used makes `infr_workspace_init` refuse the graph. Passing the
             * sum to both is how a loader stays mode-agnostic without guessing.
             *
             * 同一个字节数同时喂给两条腿：`Graph` 的构造函数在 `EVAL` 下接工作区腿、在训练模式下
             * 接激活腿，而两者只有一个会被初始化——所以另一格填 0 无害，而**被用到的那一格**填 0
             * 会让 `infr_workspace_init` 拒掉整张图。两份都传同一个和，加载器就不必猜模式。 */
            if (parameter_bytes > 0U) {
                state_bytes += parameter_bytes;
            }
            auto loaded = std::make_unique<Graph>(slot_list, node_list, mode, activation_bytes,
                                                  activation_bytes, state_bytes);
            loaded->load_constants(bytes);
            return loaded;
        },
        py::arg("path"), py::arg("mode") = "EVAL",
        "Open an .infr image and build the graph it describes, constants included");

    /* Model conversion, as a **lazy** trampoline into the pure-Python package.
     *
     * The importer needs `onnx`; this library does not. Linking that dependency into a C++ module
     * would make every consumer of an `.infr` pay for a file format they never read, so the import
     * happens inside the call and the failure is a sentence about `pip install onnx` rather than an
     * ImportError from a module the caller never asked for.
     *
     * 模型转换，是对纯 Python 包的**惰性**跳板。导入器需要 `onnx`，本库不需要。把那个依赖链进一个
     * C++ 模块，会让每个 `.infr` 的消费者为一个他永远不读的文件格式付钱，所以 import 发生在调用
     * 内部，失败时给出的是一句关于 `pip install onnx` 的说明，而不是调用方从未要求过的模块抛出的
     * ImportError。 */
    m.def(
        "tflite_check",
        [](const std::string &source) {
            py::module_ converter = py::module_::import("infinfer_import");
            return converter.attr("tflite_check")(source);
        },
        py::arg("source"), "What a .tflite model would be refused for; an empty list means it fits");
    m.def(
        "tflite_to_infr",
        [](const std::string &source, const std::string &target) {
            py::module_ converter = py::module_::import("infinfer_import");
            return converter.attr("tflite_to_infr")(source, target);
        },
        py::arg("source"), py::arg("target"),
        "Convert a .tflite model into an .infr image; returns the bytes written");

    m.def(
        "inspect",
        [](const std::string &path) {
            std::ifstream stream(path, std::ios::binary);
            if (!stream.good()) {
                throw pybind11::value_error("cannot open " + path);
            }
            const std::string bytes((std::istreambuf_iterator<char>(stream)),
                                    std::istreambuf_iterator<char>());
            infr_blob_graph blob{};
            require(infr_blob_graph_open(bytes.data(), static_cast<std::uint32_t>(bytes.size()), &blob));
            return py::make_tuple(blob.version, blob.node_count, blob.slot_count);
        },
        py::arg("path"),
        "What an .infr image says it holds: (version, node count, slot count)");

    m.def(
        "onnx_check",
        [](const std::string &source) {
            py::module_ converter = py::module_::import("infinfer_import");
            return converter.attr("onnx_check")(source);
        },
        py::arg("source"), "What an .onnx model would be refused for; an empty list means it fits");
    m.def(
        "onnx_to_infr",
        [](const std::string &source, const std::string &target) {
            py::module_ converter = py::module_::import("infinfer_import");
            return converter.attr("onnx_to_infr")(source, target);
        },
        py::arg("source"), py::arg("target"),
        "Convert an .onnx model into an .infr image; returns the bytes written");

    py::class_<Graph>(m, "Graph",
                      "One graph over three legs. Slots and nodes are lists of dicts; the arrays are "
                      "zero-copy views, so a numpy write is a write into the leg itself.")
        .def(py::init<py::sequence, py::sequence, const std::string&, std::size_t, std::size_t, std::size_t>(),
             py::arg("slots"), py::arg("nodes"), py::arg("mode") = "STEP", py::arg("workspace_bytes") = 0,
             py::arg("activation_bytes") = 0, py::arg("state_bytes") = 0)
        .def("copy_constants", [](Graph &self, const py::bytes &image) {
            const std::string bytes = image;
            return self.load_constants(bytes);
        }, py::arg("image"), "Copy every constant of a blob image into this graph's slots")
        .def("forward", &Graph::forward)
        .def("backward", &Graph::backward)
        .def("step", &Graph::step, py::arg("learning_rate"))
        .def("slot", &Graph::slot, py::arg("index"))
        .def("grad", &Graph::grad, py::arg("index"))
        .def("legs", &Graph::legs)
        .def_property_readonly(
            "slot_count",
            [](const Graph &self) { return static_cast<std::uint32_t>(self.storage().slots.size()); },
            "How many slots the graph has, so a loader's caller can check what it got")
        .def_property_readonly(
            "node_count",
            [](const Graph &self) { return static_cast<std::uint32_t>(self.storage().nodes.size()); },
            "How many nodes the graph has")
        .def_property_readonly("mode", &Graph::mode);
}
