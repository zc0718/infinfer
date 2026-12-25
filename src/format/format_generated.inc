// Generated from src/spec/format.yml by .github/project/vocab_gen.py.
// manifest-sha256: 1b7cfeb4819e8b402f3ba0259559aecbbe24a2e804f47a21880fa8628da26816
// Do not edit by hand; run `.github/project/vocab_gen.py --write` after changing the manifest.

constexpr uint8_t kMagic[8] = {0x49U, 0x4EU, 0x46U, 0x52U, 0x4BU, 0x41U, 0x54U, 0x00U};
constexpr uint32_t kHeaderSize = 24U;
constexpr uint32_t kGraphMagicOffset = 0U;
constexpr uint32_t kGraphVersionOffset = 8U;
constexpr uint32_t kGraphNodeCountOffset = 12U;
constexpr uint32_t kGraphSlotCountOffset = 16U;
constexpr uint32_t kGraphReservedOffset = 20U;
constexpr uint32_t kVersionMin = 2U;
constexpr uint32_t kVersionMax = 8U;
constexpr uint32_t kNodeSizeV2 = 36U;
constexpr uint32_t kRefMaxV2 = 10U;
constexpr uint32_t kSlotHeaderV2 = 44U;
constexpr uint32_t kNodeSizeV3 = 36U;
constexpr uint32_t kRefMaxV3 = 10U;
constexpr uint32_t kSlotHeaderV3 = 60U;
constexpr uint32_t kNodeSizeV4 = 60U;
constexpr uint32_t kRefMaxV4 = 10U;
constexpr uint32_t kSlotHeaderV4 = 60U;
constexpr uint32_t kNodeSizeV5 = 84U;
constexpr uint32_t kRefMaxV5 = 16U;
constexpr uint32_t kSlotHeaderV5 = 60U;
constexpr uint32_t kNodeSizeV6 = 92U;
constexpr uint32_t kRefMaxV6 = 16U;
constexpr uint32_t kSlotHeaderV6 = 60U;
constexpr uint32_t kNodeSizeV7 = 92U;
constexpr uint32_t kRefMaxV7 = 16U;
constexpr uint32_t kSlotHeaderV7 = 60U;
constexpr uint32_t kNodeSizeV8 = 92U;
constexpr uint32_t kRefMaxV8 = 16U;
constexpr uint32_t kSlotHeaderV8 = 60U;
constexpr uint32_t kRefMax = kRefMaxV2;

constexpr uint32_t kNodeActOffset = 1U;
constexpr uint32_t kNodeBOffset = 16U;
constexpr uint32_t kNodeDilationHOffset = 84U;
constexpr uint32_t kNodeDilationWOffset = 88U;
constexpr uint32_t kNodeInOffset = 4U;
constexpr uint32_t kNodeInCountOffset = 2U;
constexpr uint32_t kNodeOpOffset = 0U;
constexpr uint32_t kNodeOutOffset = 8U;
constexpr uint32_t kNodeOutCountOffset = 3U;
constexpr uint32_t kNodeRefsOffset = 4U;
constexpr uint32_t kNodeReservedOffset = 2U;
constexpr uint32_t kNodeWOffset = 12U;
constexpr uint32_t kSlotByteLenOffset = 40U;
constexpr uint32_t kSlotChannelCountOffset = 56U;
constexpr uint32_t kSlotDimsOffset = 24U;
constexpr uint32_t kSlotDtypeOffset = 16U;
constexpr uint32_t kSlotFlagsOffset = 45U;
constexpr uint32_t kSlotNameOffset = 0U;
constexpr uint32_t kSlotQuantKindOffset = 44U;
constexpr uint32_t kSlotRankOffset = 20U;
constexpr uint32_t kSlotReservedOffset = 46U;
constexpr uint32_t kSlotScaleOffset = 48U;
constexpr uint32_t kSlotZeroPointOffset = 52U;

struct VersionShape {
    uint32_t version;
    uint32_t node_size;
    uint32_t ref_max;
    uint32_t slot_header;
    uint32_t node_refs_offset;
    uint32_t node_params_offset;
    uint32_t node_dilation_offset;
    uint32_t node_dilation_w_offset;
    uint32_t slot_quant_offset;
    bool variadic;
};

constexpr VersionShape kVersionShapes[] = {
    {2U, 36U, 10U, 44U, 0U, 20U, 0U, 0U, 0U, false},
    {3U, 36U, 10U, 60U, 0U, 20U, 0U, 0U, 44U, false},
    {4U, 60U, 10U, 60U, 4U, 44U, 0U, 0U, 44U, true},
    {5U, 84U, 16U, 60U, 4U, 68U, 0U, 0U, 44U, true},
    {6U, 92U, 16U, 60U, 4U, 68U, 84U, 88U, 44U, true},
    {7U, 92U, 16U, 60U, 4U, 68U, 84U, 88U, 44U, true},
    {8U, 92U, 16U, 60U, 4U, 68U, 84U, 88U, 44U, true},
};

constexpr uint32_t kVersionShapeCount = sizeof(kVersionShapes) / sizeof(kVersionShapes[0]);
