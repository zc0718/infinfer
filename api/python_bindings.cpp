/*!
 * @ingroup group_api
 * @file
 * @brief [en] The Python bindings: the graph object, its three legs, and the training loop, exposed
 *            so a host can drive them with numpy.
 * @brief [zh] Python 绑定：图对象、它的三条腿，以及训练循环，暴露出来让宿主用 numpy 驱动它们。
 * @since 0.3.0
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
#include <memory>
#include <string>
#include <vector>

#include <infinfer/infinfer.h>

namespace py = pybind11;

namespace {

/*!
 * @brief [en] A status code as the name a reader can search for.
 * @brief [zh] 把状态码换成读者能检索的名字。
 * @since 0.3.0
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
 * @since 0.3.0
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
 * @since 0.3.0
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

    py::class_<Graph>(m, "Graph",
                      "One graph over three legs. Slots and nodes are lists of dicts; the arrays are "
                      "zero-copy views, so a numpy write is a write into the leg itself.")
        .def(py::init<py::sequence, py::sequence, const std::string&, std::size_t, std::size_t, std::size_t>(),
             py::arg("slots"), py::arg("nodes"), py::arg("mode") = "STEP", py::arg("workspace_bytes") = 0,
             py::arg("activation_bytes") = 0, py::arg("state_bytes") = 0)
        .def("forward", &Graph::forward)
        .def("backward", &Graph::backward)
        .def("step", &Graph::step, py::arg("learning_rate"))
        .def("slot", &Graph::slot, py::arg("index"))
        .def("grad", &Graph::grad, py::arg("index"))
        .def("legs", &Graph::legs)
        .def_property_readonly("mode", &Graph::mode);
}
