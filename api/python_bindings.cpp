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
    /*! [en] Translated operator parameters: one block per node that needs one.
     *  [zh] 翻译后的算子参数：每个需要的节点一块。 */
    struct ParamBlock {
        infr_conv2d_params conv{};
        infr_pool_params pool{};
        infr_transpose_params transpose{};
        infr_slice_params slice{};
        infr_pad_params pad{};
        infr_softmax_params softmax{};
        infr_concat_params concat{};
        infr_resize_params resize{};
        infr_conv_transpose_params conv_transpose{};
        infr_matmul_params matmul{};
        infr_split_params split{};
    };
    /* A deque, because `infr_graph_node::params` is a raw pointer that must stay put while the
     * graph is initialised.
     * 用 deque，因为 `infr_graph_node::params` 是裸指针，在建图期间不得搬动。 */
    std::deque<ParamBlock> params;
    /*! [en] Constants the loader had to invent to express an activation the registry has no
     *        kernel for -- `relu6` is `min(max(x, 0), 6)`, so it needs a slot holding 6.
     *  [zh] 为表达注册表没有内核的激活而由加载器自造的常量——`relu6` 就是 `min(max(x, 0), 6)`，
     *        所以需要一个装着 6 的槽。 */
    struct SyntheticConstant {
        std::uint32_t slot;
        float value;
    };
    std::vector<SyntheticConstant> constants;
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
     * @note [en] Three things this does that the Python-side assembly could not:
     *
     *          1. the slot table is filled from `infr_blob_slot` **field by field**, so an int8
     *             payload stays int8 and a per-channel image is refused instead of being flattened
     *             into one scale;
     *          2. a slot whose dims multiply to zero borrows its element count from the payload,
     *             because `infr_graph_init` refuses a zero-element slot and the dims alone cannot
     *             tell "unwritten" from "empty";
     *          3. the constants are copied **before** `infr_state_seal`, which is the whole point.
     *             Sealing freezes the persist leg; copying into it afterwards writes into a region
     *             the graph has already promised not to change, so the payloads never land and the
     *             graph runs on whatever was there.
     *
     * @note [zh] 三件 Python 侧拼装做不到的事：① 槽表逐字段从 `infr_blob_slot` 填，于是 int8 载荷仍
     *           然是 int8、逐通道映像被拒绝而不是被压成一个 scale；② 维度相乘为 0 的槽从载荷借元素
     *           数，因为 `infr_graph_init` 拒收零元素槽，而光看维度分不清"没写"与"空"；③ 常量在
     *           `infr_state_seal` **之前**拷进去——这才是关键。封存会冻住持久腿，之后再往里拷就是
     *           写进一个图已经承诺不再改动的区域，于是载荷永远落不下去，图跑的是那里原本的东西。
     */
    static std::unique_ptr<Graph> from_blob(const std::string &bytes, const std::string &mode,
                                           std::size_t workspace_bytes = 0U) {
        infr_blob_graph blob{};
        require(infr_blob_graph_open(bytes.data(), static_cast<std::uint32_t>(bytes.size()), &blob));

        auto store = std::make_shared<Storage>();
        std::size_t activation_bytes = 0U;
        std::size_t persistent_bytes = 0U;
        std::size_t parameter_bytes = 0U;
        for (std::uint32_t i = 0U; i < blob.slot_count; ++i) {
            infr_blob_slot slot{};
            require(infr_blob_graph_slot(&blob, i, &slot));
            std::size_t elements = 1U;
            for (std::uint32_t axis = 0U; axis < slot.rank; ++axis) {
                elements *= slot.dims[axis];
            }
            if (elements == 0U) {
                elements = slot.byte_len == 0U ? 1U : slot.byte_len;
            }
            const std::size_t bytes_per_element = slot.dtype == INFR_DTYPE_I8 ? 1U : 4U;
            if (slot.byte_len != 0U) {
                parameter_bytes += slot.byte_len;
            } else if ((slot.flags & 1U) != 0U) {
                persistent_bytes += elements * bytes_per_element;
            } else {
                activation_bytes += elements * bytes_per_element;
            }
        }
        if (activation_bytes == 0U) {
            activation_bytes = 64U;
        }
        /* Both legs get headroom. Each slot is allocated at `alignof(float)` and the request is
         * rounded up by the allocator, so summing payload sizes is a *lower* bound -- and a leg
         * that is one rounding short leaves that slot with no storage at all, which surfaces as a
         * refused constant copy rather than as a size error. 4 KiB covers the rounding of any graph
         * small enough to fit the slot table.
         *
         * 两条腿都留余量。每个槽按 `alignof(float)` 分配、请求还会被分配器向上取整，所以"载荷求和"
         * 是个**下界**——腿只差一次取整，那个槽就完全没有存储，而症状表现为"常量拷贝被拒"而不是
         * 大小错误。4 KiB 足够覆盖任何装得进槽表的图的取整。 */
        /* Generous on purpose. A convolution allocates its im2col window **during the forward
         * pass**, out of the same workspace, so sizing the leg by the slots alone makes every
         * loaded graph answer INFR_ERR_BUFFER_TOO_SMALL on its first run -- which is what this did
         * before the extra megabyte. A caller with a RAM budget can still build the `Graph` by hand
         * and pass exact sizes.
         *
         * 刻意给足。卷积在**前向过程中**从同一个工作区分配 im2col 窗口，所以只按槽的字节数定尺会让
         * 每个加载的图在第一次运行时答 INFR_ERR_BUFFER_TOO_SMALL——加上这一兆之前就是这样。有 RAM
         * 预算的调用方仍然可以手搭 `Graph` 并给准确尺寸。 */
        activation_bytes = (activation_bytes * 4U) + (1U << 20U);
        if (workspace_bytes != 0U) {
            /* A caller who knows the peak (a convolution's im2col window is allocated
             * during the forward pass, not at construction) can say so; the default is a
             * floor, not a promise.
             * 知道峰值的调用方可以直接给（卷积的 im2col 窗口是在**前向**中分配的，不是建图时）；
             * 默认值只是地板，不是承诺。 */
            activation_bytes = workspace_bytes;
        }
        persistent_bytes = (persistent_bytes * 4U) + (1U << 20U);

        /*! [en] What it takes to express a node's fused activation. Everything the image can
         *        name is either a kernel the registry already has, or a short chain of ones it
         *        has; `sign_bit` is neither and is refused.
         *  [zh] 表达一个节点的融合激活需要什么。映像能点名的，要么是注册表已有的内核，要么是
         *        几个已有内核组成的短链；`sign_bit` 两者都不是，拒绝。 */
        struct ActivationPlan {
            std::uint32_t nodes;
            std::uint32_t scratch; /* slots the chain writes through, constants excluded */
            std::uint32_t constants;
            bool supported;
        };
        const auto activation_plan = [](const char *act) -> ActivationPlan {
            if (act == nullptr || std::strcmp(act, "none") == 0) {
                return {0U, 0U, 0U, true};
            }
            if (std::strcmp(act, "relu") == 0 || std::strcmp(act, "tanh") == 0 ||
                std::strcmp(act, "sigmoid") == 0) {
                return {1U, 0U, 0U, true}; /* one node, named straight at the kernel */
            }
            if (std::strcmp(act, "silu") == 0) {
                return {2U, 1U, 0U, true}; /* x * sigmoid(x) */
            }
            if (std::strcmp(act, "relu6") == 0 || std::strcmp(act, "relu_n1_to_1") == 0) {
                return {2U, 1U, 2U, true}; /* min(max(x, low), high) */
            }
            if (std::strcmp(act, "hard_sigmoid") == 0) {
                return {4U, 3U, 4U, true}; /* clip(x/6 + 0.5, 0, 1) */
            }
            if (std::strcmp(act, "hard_swish") == 0) {
                return {5U, 4U, 4U, true}; /* x * clip(x/6 + 0.5, 0, 1) */
            }
            return {0U, 0U, 0U, false};
        };
        const auto activation_name = [](const infr_blob_node &node) { return node.act == nullptr ? "none" : node.act; };

        /* The image carries a fused activation as a node **attribute** (`conv2d` with `act =
         * relu`), and `infr_graph_node` has no field for one -- so an activated node becomes a
         * chain: the producer writes a slot the image does not name, and the chain writes the one
         * it does. Writing both into one slot would be "a slot written twice", which
         * `infr_graph_init` refuses.
         *
         * Everything the chain needs is built from kernels that already exist. The alternative --
         * refusing `relu6`, `silu`, `hard_swish` and `hard_sigmoid` because there is no kernel row
         * for them -- made every MobileNet-shaped model unloadable, and the alternative this
         * loader had before *that* was worse still: it ignored `act` and returned numbers from a
         * different network (a convolution followed by Relu came back negative).
         *
         * 映像把融合激活当成节点的**属性**（`conv2d` 带 `act = relu`），而 `infr_graph_node` 没有
         * 这一格——所以带激活的节点变成一条链：产出者写一个映像没有点名的槽，链写它点名的那一个。
         * 两个都写同一个槽会构成"槽被写了两次"，`infr_graph_init` 正是因此拒绝。
         *
         * 链需要的一切都由已有的内核拼成。另一条路——因为注册表没有它们的行而拒绝 `relu6`、
         * `silu`、`hard_swish`、`hard_sigmoid`——会让每一种 MobileNet 形状的模型都装不进来；而
         * 这个加载器在那之前的那条路更糟：它忽略 `act`、返回另一张网络的数字（接了 Relu 的卷积
         * 拿回来的是负值）。 */
        std::uint32_t split_count = 0U;
        std::uint32_t extra_slots = 0U;
        std::uint32_t extra_constants = 0U;
        std::size_t extra_persist_bytes = 0U;
        std::size_t extra_activation_bytes = 0U;
        for (std::uint32_t i = 0U; i < blob.node_count; ++i) {
            infr_blob_node node{};
            require(infr_blob_graph_node(&blob, i, &node));
            const ActivationPlan plan = activation_plan(activation_name(node));
            if (!plan.supported) {
                throw std::runtime_error(std::string("infinfer: node '") + node.op +
                                         "' asks for the fused activation '" + activation_name(node) +
                                         "', which is neither a kernel nor a chain of them");
            }
            if (plan.nodes == 0U) {
                continue;
            }
            if (node.output_count != 1U) {
                throw std::runtime_error(std::string("infinfer: node '") + node.op +
                                         "' carries an activation and " + std::to_string(node.output_count) +
                                         " outputs");
            }
            infr_blob_slot out{};
            require(infr_blob_graph_slot(&blob, node.outputs[0], &out));
            std::size_t elements = 1U;
            for (std::uint32_t axis = 0U; axis < out.rank; ++axis) {
                elements *= out.dims[axis];
            }
            split_count += plan.nodes;
            /* One more slot than the chain needs: the producer writes a slot the image does not
             * name, and the chain reads that one.
             * 比链本身多一个槽：产出者写一个映像没有点名的槽，链读的就是它。 */
            extra_slots += 1U + plan.scratch + plan.constants;
            extra_constants += plan.constants;
            extra_persist_bytes += plan.constants * elements * sizeof(float);
            extra_activation_bytes += (1U + plan.scratch) * elements * sizeof(float);
        }

        /* The invented slots are the loader's own, so they have to be paid for out of the same
         * two legs: a constant is a parameter (persist), a scratch is an activation (workspace).
         * 自造的槽是加载器自己的，所以要在同样两条腿上付账：常量是参数（持久腿），临时槽是激活
         * （工作区）。 */
        persistent_bytes += extra_persist_bytes;
        activation_bytes += extra_activation_bytes;

        store->slots.resize(blob.slot_count + extra_slots);
        for (std::uint32_t i = 0U; i < blob.slot_count; ++i) {
            infr_blob_slot slot{};
            require(infr_blob_graph_slot(&blob, i, &slot));
            if (slot.quant_kind == INFR_QUANT_PER_CHANNEL) {
                throw std::runtime_error(
                    "infinfer: slot '" + std::string(slot.name) +
                    "' is quantised per channel, and the graph ABI has no channel table; use the C "
                    "API (infr_blob_graph_slot) for this image");
            }
            infr_graph_slot &row = store->slots[i];
            std::size_t elements = 1U;
            for (std::uint32_t axis = 0U; axis < slot.rank; ++axis) {
                elements *= slot.dims[axis];
                row.shape.dims[axis] = slot.dims[axis];
            }
            if (elements == 0U) {
                elements = slot.byte_len == 0U ? 1U : slot.byte_len;
            }
            row.shape.rank = static_cast<std::uint8_t>(slot.rank);
            row.shape.elem_count = static_cast<std::uint32_t>(elements);
            row.elem_count = static_cast<std::uint32_t>(elements);
            /* `rows` and `cols` are the graph layer's two extents: `rows` is the leading one and
             * `cols` is **everything after it**. `cols = dims[1]` was right only for a 2-D slot; a
             * 4-D NHWC activation is `[N, H, W, C]` and a fully-connected reading it wants
             * `H * W * C` terms, which is exactly the product. Found by a real model: `resnet18`'s
             * `GlobalAveragePool` -> `Flatten` -> `Gemm` chain arrived as `[1, 1, 1, 512]`, the slot
             * claimed `cols = 1`, and `fc` refused a weight with 512 terms.
             *
             * `rows` 与 `cols` 是图层的两个范围：`rows` 是首维，`cols` 是**它之后的全部**。
             * `cols = dims[1]` 只对二维槽成立；四维 NHWC 激活是 `[N, H, W, C]`，而全连接读它时要的
             * 是 `H * W * C` 个项，恰好就是这个乘积。由一份真模型发现：`resnet18` 的
             * `GlobalAveragePool` -> `Flatten` -> `Gemm` 链到达时是 `[1, 1, 1, 512]`，槽说
             * `cols = 1`，于是 `fc` 拒掉了一个 512 项权重的节点。 */
            row.rows = slot.rank >= 1U ? slot.dims[0] : 1U;
            std::uint32_t cols = 1U;
            for (std::uint32_t axis = 1U; axis < slot.rank; ++axis) {
                cols *= slot.dims[axis];
            }
            row.cols = slot.rank >= 2U ? cols : static_cast<std::uint32_t>(elements);
            row.is_parameter = slot.byte_len == 0U ? 0U : 1U;
            row.dtype = slot.dtype;
            row.quant.kind = slot.quant_kind;
            row.quant.scale = slot.scale;
            row.quant.zero_point = slot.zero_point;
        }

        std::uint32_t next_scratch = blob.slot_count;
        store->nodes.reserve(blob.node_count + split_count);
        /*! [en] One more row, reading `inputs` and writing `outputs` (this version: one output).
         *  [zh] 再加一行，读 `inputs`、写 `outputs`（本版本只有一个输出）。 */
        const auto add_row = [&store](const char *op_name, std::initializer_list<std::uint32_t> inputs,
                                      std::uint32_t output) {
            auto block = std::make_unique<std::uint32_t[]>(inputs.size() + 1U);
            std::size_t at = 0U;
            for (std::uint32_t id : inputs) {
                block[at++] = id;
            }
            block[at] = output;
            store->op_names.emplace_back(op_name);
            infr_graph_node row{};
            row.op = store->op_names.back().c_str();
            row.inputs = block.get();
            row.input_count = static_cast<std::uint32_t>(inputs.size());
            row.outputs = block.get() + inputs.size();
            row.output_count = 1U;
            store->nodes.push_back(row);
            store->edges.push_back(std::move(block));
        };
        /*! [en] A workspace slot shaped like `like`.
         *  [zh] 一个与 `like` 同形的临时槽。 */
        const auto spare_slot = [&store, &next_scratch](std::uint32_t like) {
            const std::uint32_t id = next_scratch++;
            store->slots[id] = store->slots[like];
            store->slots[id].is_parameter = 0U;
            return id;
        };
        /*! [en] A constant slot shaped like `like`, filled with `value` after init.
         *  [zh] 一个与 `like` 同形的常量槽，init 之后填 `value`。
         *
         * @note [en] Full size, not one element, because `maximum`/`minimum` require both operands
         *            to have the same element count (only `scale`/`shift` read a scalar). The
         *            price is real and it is **permanent**: a `relu6` costs two tensors' worth of
         *            persist leg. Expressing the clamp with `scale`/`shift`/`relu` instead would
         *            trade that for six scratch slots, i.e. six tensors of *workspace*, which is
         *            worse for the peak a microcontroller has to fit. The fix that removes both is
         *            a kernel row for `relu6` -- `src/kernel/scalar/activation.c` already has the
         *            body -- and that is matrix work, not loader work.
         * @note [zh] 全尺寸而不是一个元素，因为 `maximum`/`minimum` 要求两侧元素数相等（只有
         *            `scale`/`shift` 读标量）。代价真实且**永久**：一个 `relu6` 要吃掉两个张量
         *            大小的持久腿。改用 `scale`/`shift`/`relu` 表达夹取，换来的是六个临时槽，
         *            即六个张量大小的**工作区**，对单片机要装下的峰值更糟。两面都能去掉的办法是
         *            给 `relu6` 一条内核行——`src/kernel/scalar/activation.c` 里本体已经写好了
         *            ——那属于矩阵工作，不属于加载器。
         */
        const auto constant_slot = [&store, &next_scratch](std::uint32_t like, float value) {
            const std::uint32_t id = next_scratch++;
            store->slots[id] = store->slots[like];
            store->slots[id].is_parameter = 1U;
            store->constants.push_back({id, value});
            return id;
        };
        for (std::uint32_t i = 0U; i < blob.node_count; ++i) {
            infr_blob_node node{};
            require(infr_blob_graph_node(&blob, i, &node));
            const std::uint32_t plan_nodes = activation_plan(activation_name(node)).nodes;
            auto block = std::make_unique<std::uint32_t[]>(node.input_count + node.output_count);
            std::memcpy(block.get(), node.inputs, node.input_count * sizeof(std::uint32_t));
            std::memcpy(block.get() + node.input_count, node.outputs,
                        node.output_count * sizeof(std::uint32_t));
            std::uint32_t scratch = 0U;
            if (plan_nodes != 0U) {
                scratch = spare_slot(node.outputs[0]);
                block[node.input_count] = scratch;
            }

            /* `mean_hw` is the image's spelling of the executor's `mean`: the node reduces the two
             * spatial axes of an NHWC tensor, which is exactly what `mean` does. Renaming here
             * keeps one vocabulary in the executor rather than adding an alias branch there.
             *
             * `mean_hw` 是映像对执行器 `mean` 的拼法：这个节点归约 NHWC 张量的两个空间轴，正是
             * `mean` 做的事。在这里改名，执行器里就只有一个词汇，而不是多一条别名分支。 */
            const char *op = node.op;
            if (std::strcmp(op, "mean_hw") == 0) {
                op = "mean";
            }
            store->op_names.emplace_back(op);
            infr_graph_node row{};
            row.op = store->op_names.back().c_str();
            row.inputs = block.get();
            row.input_count = node.input_count;
            row.outputs = block.get() + node.input_count;
            row.output_count = node.output_count;

            /* The image stores four numbers per node; the executor wants a typed struct per
             * operator, and `infr_graph_init` refuses a node whose `params` is null for every
             * operator that has one. Translating them is the whole job of this function: a blob is
             * a *transcript* of a graph, and the four words are the operator's own geometry in the
             * one encoding both importers agree on (see `onnx_subset.py`'s `"p"` fields).
             *
             * 映像每个节点存四个数；执行器要的是按算子定型的结构体，而凡是有参数的算子，
             * `infr_graph_init` 都会拒掉 `params` 为空的节点。翻译它们就是本函数的全部工作：blob 是
             * 一张图的**誊本**，那四个词是算子自己的几何，用的两个导入器都同意的唯一一种编码
             * （见 `onnx_subset.py` 的 `"p"` 字段）。 */
            const auto block_for = [&store]() -> Storage::ParamBlock & {
                store->params.emplace_back();
                return store->params.back();
            };
            const infr_graph_slot &source_slot = store->slots[node.inputs[0]];
            if ((std::strcmp(op, "conv2d") == 0) || (std::strcmp(op, "dwconv2d") == 0)) {
                if (node.input_count < 2U) {
                    throw std::runtime_error("infinfer: a convolution without a filter slot");
                }
                infr_blob_slot filter{};
                require(infr_blob_graph_slot(&blob, node.inputs[1], &filter));
                /* Filter layout in an image is `[out, kh, kw, in]` (OHWI), so the kernel and the
                 * output channel count come from the filter itself rather than from the four
                 * numbers, which only carry geometry the filter cannot express.
                 *
                 * The **input** count comes from the activation, not from the filter: a grouped
                 * filter's last extent is `in / groups`, so reading it here made every depthwise
                 * convolution describe itself as a one-channel input and `infr_conv2d_f32`
                 * refused it with INVALID_ARGUMENT -- measured, which is how this was found (the
                 * DS-CNN block, G-735). `infr_conv2d_params` documents `in_channels` as the
                 * activation's count, and `build_conv_plan` divides it by `groups` itself.
                 *
                 * **输入**通道数取自激活，不取自滤波器：分组滤波器的最后一维是 `in / groups`，
                 * 从这里读会让每个深度卷积把自己描述成单通道输入，于是 `infr_conv2d_f32` 以
                 * INVALID_ARGUMENT 拒绝它——这是实测出来的（DS-CNN 块，G-735）。
                 * `infr_conv2d_params` 把 `in_channels` 记为激活的通道数，`build_conv_plan`
                 * 自己会拿它除以 `groups`。 */
                Storage::ParamBlock &params = block_for();
                params.conv.kernel_h = filter.dims[1];
                params.conv.kernel_w = filter.dims[2];
                params.conv.out_channels = filter.dims[0];
                params.conv.in_channels = source_slot.shape.dims[3];
                params.conv.stride_h = node.params[1] == 0U ? 1U : node.params[1];
                params.conv.stride_w = params.conv.stride_h;
                params.conv.pad_h = node.params[2];
                params.conv.pad_w = params.conv.pad_h;
                params.conv.pad_bottom = params.conv.pad_h;
                params.conv.pad_right = params.conv.pad_w;
                params.conv.groups = node.params[3] == 0U ? 1U : node.params[3];
                /* A v6 image carries the dilation the four numbers cannot express; an older one
                 * reports 1 and 1, which is what an undilated convolution is.
                 *
                 * v6 映像带着那四个数表达不了的扩张；更旧的映像报 1 和 1，而那就是无扩张卷积。 */
                params.conv.dilation_h = node.dilation_h;
                params.conv.dilation_w = node.dilation_w;
                row.params = &params.conv;
            } else if (std::strcmp(op, "max_pool2d") == 0) {
                /* `p = (kernel, stride, pad, 0)`, symmetric in both axes: the importer refuses a
                 * pooling window whose padding differs between sides.
                 * `p = (核, 步长, 填充, 0)`，两个轴都对称：导入器会拒绝两侧填充不同的池化窗。 */
                Storage::ParamBlock &params = block_for();
                params.pool.kernel_h = node.params[0];
                params.pool.kernel_w = node.params[0];
                params.pool.stride_h = node.params[1] == 0U ? 1U : node.params[1];
                params.pool.stride_w = params.pool.stride_h;
                params.pool.pad_h = node.params[2];
                params.pool.pad_w = node.params[2];
                params.pool.channels = source_slot.shape.dims[3];
                row.params = &params.pool;
            } else if (std::strcmp(op, "softmax") == 0) {
                Storage::ParamBlock &params = block_for();
                params.softmax.axis = node.params[0];
                row.params = &params.softmax;
            } else if (std::strcmp(op, "concat") == 0) {
                /* The importer lowers an n-way concatenation into `n - 1` binary nodes, so the
                 * count is the node's own arity -- reading it from the four words would be a
                 * second definition of a fact the record already carries.
                 * 导入器把 n 路拼接降成 `n - 1` 个二元节点，所以数量就是节点自己的元数——从四个词里
                 * 再读一遍等于给记录已经带着的事实写第二个定义。 */
                Storage::ParamBlock &params = block_for();
                params.concat.axis = node.params[0];
                params.concat.input_count = node.input_count;
                row.params = &params.concat;
            } else if (std::strcmp(op, "transpose") == 0) {
                /* `p = (rank, packed, 0, 0)` with three bits per axis, least significant first:
                 * the rank ceiling is 4, so one word carries any permutation of any tensor here.
                 * `p = (秩, 打包, 0, 0)`，每轴三位、低位在前：秩上限是 4，一个词就装得下这里任何
                 * 张量的任何置换。 */
                Storage::ParamBlock &params = block_for();
                params.transpose.rank = node.params[0];
                for (std::uint32_t axis = 0U;
                     axis < params.transpose.rank && axis < INFR_TENSOR_MAX_RANK; ++axis) {
                    params.transpose.perm[axis] = (node.params[1] >> (3U * axis)) & 0x7U;
                }
                row.params = &params.transpose;
            } else if (std::strcmp(op, "slice") == 0) {
                /* `p = (axis, start, end, step)` with step 0 meaning 1, and the importer emits one
                 * node per axis -- which is why a single-axis struct is the right shape here.
                 * `p = (轴, 起, 止, 步长)`，步长 0 表示 1；导入器每个轴发一个节点——单轴结构体在这里
                 * 因此正好。 */
                Storage::ParamBlock &params = block_for();
                params.slice.axis_count = 1U;
                params.slice.axis[0] = node.params[0];
                params.slice.start[0] = node.params[1];
                params.slice.end[0] = node.params[2];
                params.slice.step[0] = node.params[3] == 0U ? 1 : node.params[3];
                row.params = &params.slice;
            } else if (std::strcmp(op, "pad") == 0) {
                /* `p[axis] = (before << 16) | after`, one word per axis. The rank is the input's,
                 * because the record has no room for it and does not need to: a pad node's output
                 * has its input's rank.
                 * `p[轴] = (前 << 16) | 后`，每轴一个词。秩取输入的——记录没有地方装它，也不需要：
                 * 填充节点的输出与输入同秩。 */
                Storage::ParamBlock &params = block_for();
                params.pad.rank = source_slot.shape.rank;
                for (std::uint32_t axis = 0U; axis < params.pad.rank && axis < INFR_TENSOR_MAX_RANK; ++axis) {
                    params.pad.before[axis] = node.params[axis] >> 16;
                    params.pad.after[axis] = node.params[axis] & 0xFFFFU;
                }
                params.pad.value = 0.0F; /* the importer refuses a non-zero fill */
                row.params = &params.pad;
            } else if (std::strcmp(op, "split") == 0) {
                /* `p = (axis, 0, 0, 0)`, in the layout the graph uses (NHWC), and two outputs the
                 * record already lists.
                 *
                 * `p = (轴, 0, 0, 0)`，用图自己那套布局（NHWC），两个输出记录里已经列好。 */
                Storage::ParamBlock &params = block_for();
                params.split.axis = node.params[0];
                row.params = &params.split;
            } else if (std::strcmp(op, "resize") == 0) {                /* `p = (mode, packed, 0, 0)` with eight bits per axis in NHWC order, so the rank is
                 * the input's again. The mode word is 0 for nearest and 1 for linear: the record
                 * always had the word, and until bilinear existed only one value could occur.
                 * `p = (模式, 打包, 0, 0)`，每轴八位、NHWC 顺序，所以秩同样取输入的。模式词 0 是最近邻、
                 * 1 是线性：这个词一直就在记录里，只是在双线性出现之前只有一个取值。 */
                Storage::ParamBlock &params = block_for();
                params.resize.rank = source_slot.shape.rank;
                for (std::uint32_t axis = 0U; axis < params.resize.rank && axis < INFR_TENSOR_MAX_RANK; ++axis) {
                    params.resize.out_dims[axis] = static_cast<std::int64_t>((node.params[1] >> (8U * axis)) & 0xFFU);
                }
                params.resize.mode = node.params[0] == 1U ? INFR_RESIZE_BILINEAR : INFR_RESIZE_NEAREST;
                row.params = &params.resize;
            } else if (std::strcmp(op, "transpose_conv") == 0) {
                if (node.input_count < 2U) {
                    throw std::runtime_error("infinfer: a transposed convolution without a filter slot");
                }
                infr_blob_slot filter{};
                require(infr_blob_graph_slot(&blob, node.inputs[1], &filter));
                /* Four words, two 16-bit halves each: kernel, stride, top/bottom, left/right.
                 * Both channel counts come from the filter (`[out, kh, kw, in]`), as for `conv2d`.
                 * 四个词、每个两半 16 位：核、步长、上下、左右。两侧通道数取自滤波器
                 * （`[out, kh, kw, in]`），与 `conv2d` 相同。 */
                Storage::ParamBlock &params = block_for();
                params.conv_transpose.kernel_h = node.params[0] >> 16;
                params.conv_transpose.kernel_w = node.params[0] & 0xFFFFU;
                params.conv_transpose.stride_h = node.params[1] >> 16;
                params.conv_transpose.stride_w = node.params[1] & 0xFFFFU;
                params.conv_transpose.pad_top = node.params[2] >> 16;
                params.conv_transpose.pad_bottom = node.params[2] & 0xFFFFU;
                params.conv_transpose.pad_left = node.params[3] >> 16;
                params.conv_transpose.pad_right = node.params[3] & 0xFFFFU;
                params.conv_transpose.out_channels = filter.dims[0];
                params.conv_transpose.in_channels = filter.dims[3];
                row.params = &params.conv_transpose;
            } else if (std::strcmp(op, "matmul") == 0) {
                /* `p = (m, k, n, transpose_b)` -- the order the image stores it, which is not the
                 * struct's order; swapping them would make a square matmul look correct.
                 * `p = (m, k, n, transpose_b)`——映像的存法，不是结构体的顺序；交换两者会让方阵乘法
                 * 看起来正确。 */
                Storage::ParamBlock &params = block_for();
                params.matmul.m = node.params[0];
                params.matmul.k = node.params[1];
                params.matmul.n = node.params[2];
                params.matmul.transpose_b = node.params[3];
                row.params = &params.matmul;
            }

            store->nodes.push_back(row);
            store->edges.push_back(std::move(block));

            if (plan_nodes != 0U) {
                /* The chain, in the formulas the importer guarantees it accepted: `relu6` is
                 * `Clip(0, 6)`, `hard_sigmoid` is `alpha = 1/6, beta = 0.5`, `hard_swish` is
                 * `x * hard_sigmoid(x)` and `silu` is `x * sigmoid(x)`. Composed from kernels the
                 * registry already carries, so nothing here needs a matrix row of its own.
                 *
                 * 这条链用的公式正是导入器保证它接受的那些：`relu6` 是 `Clip(0, 6)`，
                 * `hard_sigmoid` 是 `alpha = 1/6, beta = 0.5`，`hard_swish` 是
                 * `x * hard_sigmoid(x)`、`silu` 是 `x * sigmoid(x)`。全部由注册表已经带着的内核
                 * 组成，所以这里没有一行需要自己的矩阵格。 */
                const char *act = activation_name(node);
                const std::uint32_t target = node.outputs[0];
                if (std::strcmp(act, "relu") == 0 || std::strcmp(act, "tanh") == 0 ||
                    std::strcmp(act, "sigmoid") == 0) {
                    add_row(act, {scratch}, target);
                } else if (std::strcmp(act, "silu") == 0) {
                    const std::uint32_t gate = spare_slot(scratch);
                    add_row("sigmoid", {scratch}, gate);
                    add_row("mul", {scratch, gate}, target);
                } else if ((std::strcmp(act, "relu6") == 0) || (std::strcmp(act, "relu_n1_to_1") == 0)) {
                    const bool six = std::strcmp(act, "relu6") == 0;
                    const std::uint32_t low = constant_slot(scratch, six ? 0.0F : -1.0F);
                    const std::uint32_t high = constant_slot(scratch, six ? 6.0F : 1.0F);
                    const std::uint32_t held = spare_slot(scratch);
                    add_row("maximum", {scratch, low}, held);
                    add_row("minimum", {held, high}, target);
                } else {
                    /* `hard_sigmoid` and `hard_swish` share four steps; `hard_swish` multiplies
                     * the gate by the input it came from.
                     * `hard_sigmoid` 与 `hard_swish` 共用四步；后者再拿输入乘这道门。 */
                    const std::uint32_t sixth = constant_slot(scratch, 1.0F / 6.0F);
                    const std::uint32_t half = constant_slot(scratch, 0.5F);
                    const std::uint32_t low = constant_slot(scratch, 0.0F);
                    const std::uint32_t high = constant_slot(scratch, 1.0F);
                    const std::uint32_t scaled = spare_slot(scratch);
                    const std::uint32_t shifted = spare_slot(scratch);
                    const std::uint32_t held = spare_slot(scratch);
                    const std::uint32_t gate = std::strcmp(act, "hard_swish") == 0 ? spare_slot(scratch) : target;
                    add_row("mul", {scratch, sixth}, scaled);
                    add_row("add", {scaled, half}, shifted);
                    add_row("maximum", {shifted, low}, held);
                    add_row("minimum", {held, high}, gate);
                    if (std::strcmp(act, "hard_swish") == 0) {
                        add_row("mul", {scratch, gate}, target);
                    }
                }
            }
        }

        /* The plan and the chain have to agree about how many slots each activation costs, or the
         * tables are sized wrong in a way nothing downstream would report. Cheap to check, so it
         * is checked.
         * 计划与链对每种激活占多少槽必须一致，否则表的尺寸就是错的，而下游没有任何东西会报这件事。
         * 检查很便宜，所以检查。
         */
        if ((next_scratch != blob.slot_count + extra_slots) ||
            (store->constants.size() != extra_constants)) {
            throw std::runtime_error("infinfer: the activation plan and its lowering disagree");
        }

        store->scratch.assign(activation_bytes, 0U);
        store->retain.assign(activation_bytes, 0U);
        store->persist.assign(persistent_bytes + parameter_bytes, 0U);

        auto graph = std::make_unique<Graph>(store, mode, activation_bytes, persistent_bytes + parameter_bytes);
        const std::int32_t copied = infr_blob_graph_constants(&blob, graph->graph());
        if (copied < 0) {
            throw std::runtime_error(std::string("infinfer: constants -> ") +
                                     status_name(static_cast<infr_status>(copied)));
        }
        /* The invented constants land here, in the same window the image's own constants use --
         * after the persist leg exists and **before** it is sealed. Sealing is what makes the
         * region read-only, so a write afterwards would be refused or lost.
         * 自造的常量落在与映像自带常量同一个窗口里——持久腿已经存在、且**尚未**封存。封存正是让区域
         * 变成只读的那一步，其后的写入会被拒或丢失。 */
        for (const Storage::SyntheticConstant &constant : store->constants) {
            auto *values = static_cast<float *>(infr_graph_slot_data(graph->graph(), constant.slot));
            if (values == nullptr) {
                throw std::runtime_error("infinfer: an invented constant slot has no storage");
            }
            std::fill(values, values + store->slots[constant.slot].elem_count, constant.value);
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
