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

#include <algorithm>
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
 * @brief [en] The numpy dtype matching a slot's `infr_dtype`.
 * @brief [zh] 与槽的 `infr_dtype` 对应的 numpy dtype。
 * @since 0.1.0
 *
 * @note [en] NumPy has no standard bfloat16 dtype, so BF16 is exposed as `uint16` raw 16-bit
 *           bits: the array is still a zero-copy view of the leg, and converting those bits to
 *           float32 is `infr_bf16_to_f32`'s job, not a silent reinterpretation here.
 * @note [zh] NumPy 没有标准 bfloat16 dtype，所以 BF16 以 `uint16` 原始 16 位比特暴露：数组仍
 *           是那条腿的零拷贝视图，把这些比特转成 float32 是 `infr_bf16_to_f32` 的事，而不是这里
 *           的静默重解释。
 */
py::dtype numpy_dtype_for(infr_dtype dtype) {
    switch (dtype) {
    case INFR_DTYPE_F32:
        return py::dtype("float32");
    case INFR_DTYPE_F16:
        return py::dtype("float16");
    case INFR_DTYPE_BF16:
        return py::dtype("uint16");
    case INFR_DTYPE_I8:
        return py::dtype("int8");
    case INFR_DTYPE_U8:
        return py::dtype("uint8");
    case INFR_DTYPE_I16:
        return py::dtype("int16");
    case INFR_DTYPE_I32:
        return py::dtype("int32");
    default:
        throw py::value_error("slot dtype has no numpy representation");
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
    /*! [en] Operand ids laid out by `infr_blob_graph_build`; every node of a blob-built graph
     *        points into this block.
     *  [zh] 由 `infr_blob_graph_build` 排布的操作数编号；blob 搭出的图的每个节点都指向这块。 */
    std::vector<std::uint32_t> refs;
    /*! [en] Typed parameter blocks and per-channel scale tables written by
     *        `infr_blob_graph_build`: node `params` and slot `quant.channel_scales` point here, so
     *        the arena must outlive the graph.
     *  [zh] 由 `infr_blob_graph_build` 写入的定型参数块与逐通道 scale 表：节点的 `params` 与槽的
     *        `quant.channel_scales` 指向这里，所以这块区必须比图活得更久。 */
    struct alignas(8) ParamArenaWord {
        std::uint8_t bytes[8]{};
    };
    std::vector<ParamArenaWord> param_arena;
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


/* Turn a status into an exception that also names the **stage**. Every step of loading can answer
 * INVALID_ARGUMENT, and "somewhere in the loader" is not a diagnosis; the stage is what makes the
 * next run informative.
 *
 * 把状态变成异常，并带上**阶段名**。加载的每一步都可能答 INVALID_ARGUMENT，而"加载器某处"不是
 * 诊断；有了阶段名，下一次运行才有信息量。
 */
void stage(const char *what, infr_status status) {
    if (status != INFR_OK) {
        throw std::runtime_error(std::string("infinfer: ") + what + " -> " + status_name(status));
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
        /* The legs are initialised **in place**, as members, because `infr_graph_init` keeps the
         * pointer it is handed (`graph->workspace = workspace;`) rather than copying the region.
         * Handing it a local and copying into the member afterwards left the graph pointing at a
         * dead stack frame: the sizes were right and every allocation still failed, which is why
         * raising the workspace to 16 MiB changed nothing.
         *
         * 腿**就地**初始化成成员，因为 `infr_graph_init` 保存的是传给它的指针
         * （`graph->workspace = workspace;`），而不是拷贝区域。交给它一个局部变量、事后再拷进成员，
         * 图就指向了一个已经死掉的栈帧：尺寸是对的，而每次分配仍然失败——这正是把工作区加到 16 MiB
         * 也没变化的原因。 */
        if (retains) {
            check(infr_activation_init(&activation_, retain_.data(), retain_.size()));
        } else {
            check(infr_workspace_init(&workspace_, scratch_.data(), scratch_.size()));
        }
        if (persists) {
            check(infr_state_init(&state_, persist_.data(), persist_.size()));
        }
        check(infr_graph_init(&graph_, parsed, slots_.data(), static_cast<std::uint32_t>(slots_.size()),
                              nodes_.data(), static_cast<std::uint32_t>(nodes_.size()),
                              retains ? nullptr : &workspace_, retains ? &activation_ : nullptr,
                              persists ? &state_ : nullptr));
        if (persists) {
            check(infr_state_seal(&state_));
        }
        mode_ = mode;
    }

    /* The C enum is not a registered Python type, and registering one would invent a second
     * spelling of codes the C API already defines; an `int` plus `status_name` keeps one
     * vocabulary. Returning the enum made the first enabled build fail at the very first call.
     *
     * C 的枚举不是注册过的 Python 类型，而给它注册一个等于给 C API 已定义的码再发明一套拼写；
     * `int` 加 `status_name` 保持单一词汇。直接返回枚举会让第一个被打开的构建在第一次调用就失败。 */
    /*!
     * @brief [en] Build a graph straight from an `.infr` image, in C++, in the one order that works.
     * @brief [zh] 直接从一个 `.infr` 映像在 C++ 里建图，用**唯一可行的那个顺序**。
     * @since 0.1.0
     *
     * @note [en] The translation lives in the C core: `infr_blob_graph_plan` sizes the tables,
     *           `infr_blob_graph_build` writes them with typed parameters, operator aliases and
     *           lowered activations, and `infr_blob_graph_constants` fills both the image's
     *           payloads and the constants a lowering invented. This function supplies the storage
     *           those tables point into, sizes the legs, and copies the constants **before**
     *           `infr_state_seal` -- sealing freezes the persist leg, so a write afterwards would
     *           land in a region the graph has promised not to change.
     * @note [zh] 翻译住在 C 核心里：`infr_blob_graph_plan` 算表的尺寸，`infr_blob_graph_build`
     *           写出表并翻译定型参数、算子别名与激活降级，`infr_blob_graph_constants` 同时填映像载荷
     *           与降级自造的常量。本函数只提供这些表指向的存储、给两条腿定尺，并在
     *           `infr_state_seal` **之前**拷入常量——封存会冻住持久腿，之后再写就是写进一个图已经
     *           承诺不再改动的区域。
     */
    static std::unique_ptr<Graph> from_blob(const std::string &bytes, const std::string &mode,
                                           std::size_t workspace_bytes = 0U) {
        infr_blob_graph blob{};
        require(infr_blob_graph_open(bytes.data(), static_cast<std::uint32_t>(bytes.size()), &blob));

        /* The translation is the C core's: `plan` sizes the tables, `build` writes them with typed
         * parameters, aliases and lowered activations, and `constants` fills both the image's
         * payloads and the constants a lowering invented. The storage passed here outlives the
         * graph, so every pointer `infr_blob_graph_build` installs stays valid.
         *
         * 翻译归 C 核心：`plan` 算表的尺寸，`build` 写出表并翻译定型参数、别名与激活降级，
         * `constants` 同时填映像载荷与降级自造的常量。这里传入的存储比图活得更久，于是
         * `infr_blob_graph_build` 装上的每个指针都一直有效。 */
        infr_blob_plan plan{};
        stage("blob plan", infr_blob_graph_plan(&blob, &plan));

        auto store = std::make_shared<Storage>();
        store->slots.resize(plan.slot_count);
        store->nodes.resize(plan.node_count);
        store->refs.resize(plan.edge_count);
        store->param_arena.resize((static_cast<std::size_t>(plan.param_bytes) + 7U) / 8U);
        stage("blob build",
              infr_blob_graph_build(&blob, plan.slot_count != 0U ? store->slots.data() : nullptr, plan.slot_count,
                                    plan.node_count != 0U ? store->nodes.data() : nullptr, plan.node_count,
                                    plan.edge_count != 0U ? store->refs.data() : nullptr, plan.edge_count,
                                    store->param_arena.empty() ? nullptr : static_cast<void *>(store->param_arena.data()),
                                    plan.param_bytes));

        /* Legs keep the Python loader's headroom: the plan reports each slot rounded to
         * `alignof(float)`, and this loader adds room for the forward-time workspace a convolution
         * allocates (its im2col window) plus margin. A caller with a RAM budget can pass an exact
         * `workspace_bytes`; the default is a floor, not a promise.
         *
         * 两条腿保留 Python 加载器的余量：计划按 `alignof(float)` 取整报告每个槽，本加载器另留卷积
         * 前向中分配的临时空间（im2col 窗口）加余量。有 RAM 预算的调用方可以给准确的
         * `workspace_bytes`；默认值只是地板，不是承诺。 */
        std::size_t activation_bytes = (static_cast<std::size_t>(plan.workspace_bytes) * 4U) + (1U << 20U);
        if (workspace_bytes != 0U) {
            activation_bytes = workspace_bytes;
        }
        const std::size_t persist_bytes = (static_cast<std::size_t>(plan.state_bytes) * 4U) + (1U << 20U);
        store->scratch.assign(activation_bytes, 0U);
        store->retain.assign(activation_bytes, 0U);
        store->persist.assign(persist_bytes, 0U);

        auto graph = std::make_unique<Graph>(store, mode, activation_bytes, persist_bytes);
        const std::int32_t copied = infr_blob_graph_constants(&blob, graph->graph());
        if (copied < 0) {
            throw std::runtime_error(std::string("infinfer: constants -> ") +
                                     status_name(static_cast<infr_status>(copied)));
        }
        graph->seal();
        return graph;
    }

    /* The loader is the one caller that needs the object itself rather than a view: it puts a
     * blob's payloads where `infr_graph_slot_data` points, and that call wants `infr_graph *`.
     * 加载器是唯一需要对象本身、而不是视图的调用方：它要把 blob 的载荷放到
     * `infr_graph_slot_data` 指的位置，而那个调用要的是 `infr_graph *`。 */
    infr_graph *graph() { return &graph_; }
    void seal() { require(infr_state_seal(&state_)); }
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

    /*!
     * @brief [en] Initialise from an already-built table, and **do not seal**.
     * @brief [zh] 用已经建好的表初始化，且**不封存**。
     *
     * @note [en] Sealing is deferred to the caller because the loader has one more write to do --
     *            the constants -- and the persist leg refuses writes once sealed. The public
     *            constructor has no such write, so it seals immediately.
     * @note [zh] 封存交给调用方，因为加载器还有一次写要做——常量——而持久腿一旦封存就拒绝写入。
     *           公开构造函数没有这次写，所以它立刻封存。
     */
    Graph(std::shared_ptr<Storage> store, const std::string &mode, std::size_t workspace_bytes,
          std::size_t state_bytes)
        : store_(std::move(store)) {
        const infr_graph_mode parsed = parse_mode(mode);
        const bool retains = parsed != INFR_GRAPH_EVAL;
        const bool persists = state_bytes > 0U;
        /* In place, not on the stack: `infr_graph_init` keeps the pointer. See the public
         * constructor for the measurement that named this.
         *
         * 就地初始化，而不是放在栈上：`infr_graph_init` 保存的是指针。量出这件事的过程写在公开
         * 构造函数那里。 */
        if (retains) {
            stage("activation leg",
                  infr_activation_init(&activation_, store_->retain.data(), store_->retain.size()));
        } else {
            stage("workspace leg",
                  infr_workspace_init(&workspace_, store_->scratch.data(), store_->scratch.size()));
        }
        if (persists) {
            stage("state leg", infr_state_init(&state_, store_->persist.data(), store_->persist.size()));
        }
        stage("graph init", infr_graph_init(&graph_, parsed, store_->slots.data(),
                                           static_cast<std::uint32_t>(store_->slots.size()),
                                           store_->nodes.data(),
                                           static_cast<std::uint32_t>(store_->nodes.size()),
                                           retains ? nullptr : &workspace_,
                                           retains ? &activation_ : nullptr,
                                           persists ? &state_ : nullptr));
        mode_ = mode;
        (void)workspace_bytes;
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
        /* `dtype == 0` is the legacy spelling for f32, exactly as `infr_graph_init` reads it. */
        const infr_dtype dtype = slot.dtype == static_cast<infr_dtype>(0) ? INFR_DTYPE_F32 : slot.dtype;
        const std::size_t width = infr_dtype_size(dtype);
        if (width == 0U) {
            throw py::value_error("slot has an unknown dtype");
        }
        py::dtype numpy_dtype = numpy_dtype_for(dtype);
        const auto* hold = new std::shared_ptr<Storage>(store_);
        py::capsule base(hold, [](void* owned) { delete static_cast<std::shared_ptr<Storage>*>(owned); });
        const std::vector<py::ssize_t> shape{static_cast<py::ssize_t>(slot.elem_count)};
        const std::vector<py::ssize_t> strides{static_cast<py::ssize_t>(width)};
        return py::array(numpy_dtype, shape, strides, static_cast<const void*>(data), base);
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
        [](const std::string &path, const std::string &mode,
            std::size_t workspace_bytes) -> std::unique_ptr<Graph> {
            std::ifstream stream(path, std::ios::binary);
            if (!stream.good()) {
                throw pybind11::value_error("cannot open " + path);
            }
            const std::string bytes((std::istreambuf_iterator<char>(stream)),
                                    std::istreambuf_iterator<char>());
            return Graph::from_blob(bytes, mode, workspace_bytes);
        },
        py::arg("path"), py::arg("mode") = "EVAL", py::arg("workspace_bytes") = 0,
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
        "infr_to_onnx",
        [](const std::string &source, const std::string &target) {
            py::module_ converter = py::module_::import("infinfer_import");
            return converter.attr("infr_to_onnx")(source, target);
        },
        py::arg("source"), py::arg("target"),
        "Export an .infr image back to ONNX; returns the bytes written");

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
