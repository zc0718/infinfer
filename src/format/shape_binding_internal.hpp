// Conan::ImportStart
#pragma once

#include <stdint.h>

#include <infinfer/format/blob_graph.h>
// Conan::ImportEnd

/*!
 * @ingroup group_format
 * @file shape_binding_internal.hpp
 *
 * @brief [en] Internal bridge between the bounded shape table (structure class
 *            E) and the graph translator.
 * @brief [zh] 有界形状表（结构 E 类）与图翻译器之间的内部桥梁。
 * @since 0.1.0
 *
 * @note [en] The binding lives outside `blob_graph.cpp` so that translation
 *            unit's static-stack budget stays meaningful: the bounded shape
 *            table adds a few small calls (open, apply, count) that would
 *            otherwise sit in the same frame total as the translator itself.
 * @note [zh] 绑定逻辑放在 `blob_graph.cpp` 之外，让该编译单元的静态栈预算保持
 *            有意义：有界形状表只增加几个小调用（打开、应用、计数），否则它们会和
 *            翻译器一起挤在同一份帧总量里。
 */

namespace infr_detail {

/* Structure class E (ADR-E9): a bounded shape table carried as a META record
 * selects one allowed shape at plan time and overrides the declared dims of the
 * runtime slots that entry names. The binding borrows the image's container
 * view and never allocates; an image without a shape table binds nothing.
 *
 * 结构 E 类（ADR-E9）：作为 META 记录携带的有界形状表在计划期选中一个允许形状，
 * 覆盖该表项点名的运行期槽的声明 dim。绑定借用映像的容器视图、从不分配内存；
 * 没有形状表的映像不绑定任何东西。 */
struct ShapeBinding {
    infr_container container{};
    uint32_t shape_index{};
    uint32_t override_count{};
    bool active{false};
};

/* True when the image carries a well-formed bounded shape table; `count_out`
 * receives the number of allowed shapes. `false` for bare graphs, containers
 * without the record and images that failed to open.
 *
 * 映像携带良构有界形状表时返回 true；`count_out` 接收允许形状个数。裸图、没有该
 * 记录的容器与未打开的映像返回 false。 */
bool blob_has_shape_table(const infr_blob_graph* blob, uint32_t* count_out = nullptr);

/* Open a binding for one allowed shape. `INFR_ERR_UNSUPPORTED` when the image
 * carries no shape table; `INFR_ERR_INVALID_ARGUMENT` for a bad pointer or an
 * out-of-range shape index.
 *
 * 为某个允许形状打开绑定。映像没有形状表返回 `INFR_ERR_UNSUPPORTED`；空指针或
 * 越界形状下标返回 `INFR_ERR_INVALID_ARGUMENT`。 */
infr_status open_shape_binding(const infr_blob_graph* blob, uint32_t shape_index, ShapeBinding* out);

/* Apply the bound shape's override for `slot_index`, if that shape names the
 * slot. The table is validated in strictly ascending slot order, so the walk
 * stops as soon as it passes the slot.
 *
 * 若绑定形状点名了 `slot_index` 就应用其覆盖。表已按槽下标严格升序校验，所以走
 * 过该槽即可停。 */
infr_status apply_shape_override(const ShapeBinding* binding, uint32_t slot_index, infr_blob_slot* slot);

/* Cross-check an image's shape table against its slot records: every override
 * must name a slot that exists and carries no payload (a runtime slot; a
 * constant keeps the geometry its bytes define). Returns `INFR_OK` when the
 * image has no shape table.
 *
 * 把映像的形状表对着它的槽记录交叉校验：每条覆盖必须点名一个存在且无载荷的槽
 * （运行期槽；常量保持其字节定义的几何）。映像没有形状表时返回 `INFR_OK`。 */
infr_status validate_shape_table_slots(const infr_container* container, const infr_blob_graph* blob);

/* Plan an image with an optional bound shape (`binding == nullptr` is the
 * unbound path, which refuses images that carry a shape table) and fill the
 * graph tables for an already computed plan. Both live in `blob_graph.cpp`
 * because they drive the translation walker; the shape-bound public entry
 * points live in `shape_binding.cpp`.
 *
 * 可选绑定形状下的计划（`binding == nullptr` 为未绑定路径，会拒绝携带形状表的
 * 映像）以及按已算好的计划填图表。两者放在 `blob_graph.cpp`（它们驱动翻译遍历）；
 * 绑定形状的公开入口放在 `shape_binding.cpp`。 */
infr_status plan_with_binding(const infr_blob_graph* blob, const ShapeBinding* binding, infr_blob_plan* out);
infr_status build_tables(const infr_blob_graph* blob, const ShapeBinding* binding, const infr_blob_plan& plan,
                         infr_graph_slot* slots, uint32_t slot_capacity, infr_graph_node* nodes, uint32_t node_capacity,
                         uint32_t* edges, uint32_t edge_capacity, void* params, uint32_t param_capacity);

} // namespace infr_detail
