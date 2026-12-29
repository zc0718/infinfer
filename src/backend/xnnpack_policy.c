// Conan::ImportStart
#include <infinfer/runtime/backend.h>

#include <string.h>

#include <infinfer/format/container.h>

#if defined(_WIN32)
#include <windows.h>
#else
#include <unistd.h>
#endif
// Conan::ImportEnd

/*!
 * @ingroup group_vendor
 * @file
 * @brief [en] The only decision the float convolution backend makes before it
 * runs: is this convolution large enough that the thread pool pays for itself?
 * @brief [zh] float
 * 卷积后端在跑之前唯一要做的判断：这个卷积大到值得用线程池了吗？
 * @note [en] Why a translation unit of its own. The number is a **decision**,
 * and a decision has to be readable in every build -- including the default
 * one, where the vendor backend is compiled out and there is nothing to run.
 * Keeping it beside the vendor bodies would make it invisible exactly in the
 * build the tests use; putting it inside the vendor unit would also make the
 * coverage gate's "this artifact came from a vendor build" rule fire on a file
 * that has no vendor code in it.
 * @note [zh]
 * 为什么单独一个翻译单元。这个数字是一条**决策**，而决策必须在**每一种**构建里都读得到
 * ——包括默认构建：那里厂商后端被编掉，没有东西可跑。把它塞在厂商主体旁边，它恰好会在测试所用的
 * 那种构建里不可见；放进厂商单元还会让覆盖率门禁"这份产物来自厂商构建"的规则落在一个并不含厂商
 * 代码的文件上。
 * @note [en] What is stored here, and what is deliberately not. Stored: the
 * gate, the measured bracket it has to sit inside, and the provenance of both.
 * Not stored: the six timing points. They are evidence, nothing reads them at
 * run time, and a table nobody reads is a table that drifts. The points live in
 * `.github/project/qa/prep/xnnpack_policy_points.json`, and
 * `.github/project/qa/prep/measure_xnnpack_policy.py --check` holds this file
 * to them.
 * @note [zh]
 * 这里存什么、故意不存什么。存：门限、门限必须落在其中的实测区间、两者的出处。不存：
 * 六个计时点。它们是证据，运行期一条也不读，而没人读的表一定会腐烂。六个点放在
 * `.github/project/qa/prep/xnnpack_policy_points.json`，
 * `.github/project/qa/prep/measure_xnnpack_policy.py --check`
 * 负责把本文件与它们对齐。
 * @since 0.1.0
 */

/* The measured bracket, in multiply-accumulates: the largest convolution where
 * the pool was measured to be **slower**, and the smallest where it was
 * measured to be **faster**. Everything strictly between them is unmeasured,
 * which is why the gate is a point inside the bracket and not one of its edges
 * -- an edge would encode an interpolation nobody performed.
 *
 * 实测区间（单位乘加次数）：有池测得**更慢**的最大卷积，与测得**更快**的最小卷积。两者之间严格
 * 内部是没有量过的区域，所以门限取区间内的一个点、而不是区间端点——取端点等于把一次没人做过的
 * 插值写成了事实。
 */
#define INFR_POLICY_MAX_MEASURED_LOSER ((uint64_t)331776)
#define INFR_POLICY_MIN_MEASURED_WINNER ((uint64_t)2663424)

/* The gate. Comfortably above the largest measured loser and well below the
 * smallest measured winner: waking workers costs tens of microseconds, and
 * below this point the convolution does not have tens of microseconds to give
 * back.
 *
 * 门限。比最大的实测"输家"高得多、比最小的实测"赢家"低得多：唤醒工作者的代价是几十微秒，而在
 * 这一点以下，卷积没有几十微秒可以还回来。
 */
#define INFR_POLICY_MIN_MACS ((uint64_t)1331712)
/* Which sweep these three numbers come from, and why it is not the older one.
 *
 * The pool width is part of the arrangement, and it moves the crossover by more than an order of
 * magnitude: measured on 2026-12-04 on the same machine and the same shapes, an 8-wide pool won
 * 0.17x-0.58x (faster) at every point from 2.6M MACs up, while a 128-wide pool lost 5x-2005x at
 * every point up to 40M and only won past ~200M. The constants above are minted from the **8-wide**
 * sweep, because that is the width `INFR_POLICY_DEFAULT_WORKERS` caps the pool at -- a gate measured
 * at one width and a pool created at another are two arrangements glued together, which is exactly
 * the state this file was in before 2026-12-04 (8M gate from the 128-wide sweep + a pool capped at 8).
 *
 * The 128-wide sweep is kept in `.github/project/qa/prep/xnnpack_policy_points.json` as a historical
 * set: it is where the original 8M gate came from, and it is the evidence that `pthreadpool_create(0)`
 * is not a wide pool but a pool wider than the work can feed.
 *
 * 这三个数字来自哪一次扫描，以及为什么不是更早的那一次。池宽度是排法的一部分，而它会把交叉点移动
 * 一个数量级以上：2026-12-04 在同一台机器、同一批形状上实测，8 宽的池在 2.6M 乘加以上每一点都赢
 * （0.17×-0.58×，即更快），128 宽的池到 40M 为止每一点都亏（5×-2005×），要到 ~200M 之上才赢。
 * 上面的常量铸自 **8 宽**那次扫描，因为 `INFR_POLICY_DEFAULT_WORKERS` 封顶的就是 8——用一个宽度上
 * 量的门限去配另一个宽度创建的池，等于把两种排法粘在一起，而这正是本文件在 2026-12-04 之前的状态
 * （8M 门限来自 128 宽扫描 + 池被封到 8）。128 宽那次保留在 `xnnpack_policy_points.json` 里作为
 * 历史集合：8M 门限出自它，而它也是"`pthreadpool_create(0)` 不是宽池、而是比工作负载还宽的池"
 * 的证据。 */

/* A gate outside the bracket means a measured point is being ignored, which is
 * how a decision turns into a habit. Checked at compile time here, and again
 * from the evidence by the generator.
 *
 * 门限落在区间外，意味着某个实测点被无视了——决策就是这样退化成习惯的。这里在编译期挡一次，
 * 生成器再用证据挡一次。
 */
_Static_assert(INFR_POLICY_MIN_MACS > INFR_POLICY_MAX_MEASURED_LOSER,
               "the gate must sit above the largest convolution measured to lose");
_Static_assert(INFR_POLICY_MIN_MACS < INFR_POLICY_MIN_MEASURED_WINNER,
               "the gate must sit below the smallest convolution measured to win");

/*: Schema of the **table**, not of the envelope: a change of methodology (a
 * different shape family, a different measurement protocol) bumps this, and
 * blobs from the old schema stop being adopted. That is the whole point of
 * splitting it from the blob version -- the envelope can stay readable while
 * what it carries stops being true.
 *
 * 表**内容**的
 * schema，不是封套的：方法学一改（换了形状族、换了测量协议）就抬它，旧 schema
 * 的 blob 不再被采用。把它与 blob
 * 版本分开正是为此——封套照样能读，而它承载的结论已经不成立了。 */
#define INFR_POLICY_SCHEMA 1U

/* The decision in force, and the pool width it was measured at. Defaults are
 * the compiled-in policy; `infr_backend_policy_import` replaces both,
 * `infr_backend_policy_reset` restores them.
 *
 * 生效中的决策，以及它被测量时的池宽度。默认值就是编译内置的策略；`infr_backend_policy_import`
 * 替换两者，`infr_backend_policy_reset` 恢复它们。
 *
 * Concurrency: two plain words written by one call. A process that imports
 * while a convolution is in flight can see the gate change between two calls;
 * the contract is the one every configuration path in this library has --
 * import before inference starts. A lock here would protect a value that has no
 * meaning mid-flight anyway.
 *
 * 并发：一次调用写两个普通字。在卷积进行中导入，可能让门限在两次调用之间变化；契约与本库每一条
 * 配置路径相同——**先导入，再推理**。在这里加锁保护的是一份在飞行中途本来就没有意义的值。
 */
static uint64_t s_min_macs = INFR_POLICY_MIN_MACS;
static size_t s_workers = 0U;

/* The compiled-in pool width: `min(usable CPUs, this)`. Not a preference -- a
 * measurement.
 *
 * Swept on 2026-12-04 with `.github/project/qa/measure/provision_policy.cxx`,
 * same shapes, same machine (128 online CPUs), only the worker count differing.
 * Ratio is pooled / single-threaded at a 40M-MAC 3x3 convolution, so anything
 * below 1 is a win:
 *
 *   workers   40M dense   dw 5M
 *   4         0.30x       0.31x
 *   8         0.18x       0.26x
 *   16        0.16x       0.36x
 *   32        0.16x       0.30x
 *   64        0.14x       0.30x
 *   128       5.11x WORSE 10.45x WORSE
 *
 * `pthreadpool_create(0)` -- "one worker per hardware thread" -- is the last
 * row, and it was the shipped default until this constant existed: on a
 * many-core host that is not a wide pool, it is a pool wider than the work can
 * feed. Eight sits inside the measured-good band by a wide margin and equals
 * the CPU count on the small devices this backend targets, which is why it is a
 * cap rather than a target: a device that measured its own width gets it from a
 * provisioned blob.
 *
 * 编译内置的池宽度：`min(可用 CPU 数, 这个值)`。不是偏好，是测量结果。
 *
 * 2026-12-04 用 `.github/project/qa/measure/provision_policy.cxx`
 * 扫的：同一批形状、同一台机器 （128 个在线 CPU），只有工作者数量不同。比值是
 * 40M 乘加的 3x3 卷积上"带池 / 单线程"，小于 1
 * 就是赢：数字见上。`pthreadpool_create(0)`（"每硬件线程一个"）是最后一行，而它在本常量出现
 * 之前正是出货默认值：在多核宿主上那不是宽池，而是一个比工作负载还宽的池。8
 * 稳稳落在实测的"好" 带里，又等于本后端面向的小设备的 CPU
 * 数——所以它是**上限**而不是目标：量过自己的设备会从刷写的 blob
 * 里拿到自己的宽度。 */
#define INFR_POLICY_DEFAULT_WORKERS ((size_t)8)

/* Blob offsets, in bytes. Every field is little-endian and written by hand: the
 * format is read by tools on other hosts, so the host's byte order must not
 * leak into it.
 *
 * blob
 * 偏移（字节）。每个字段都是小端、逐字节写出：这个格式会被别的主机上的工具读，所以宿主的字节序
 * 不能漏进去。 */
enum {
    INFR_POLICY_OFF_MAGIC = 0,     /* "IPOL" */
    INFR_POLICY_OFF_VERSION = 4,   /* u16 */
    INFR_POLICY_OFF_RESERVED = 6,  /* u16, must be zero */
    INFR_POLICY_OFF_SIZE = 8,      /* u32, equal to INFR_BACKEND_POLICY_BLOB_SIZE */
    INFR_POLICY_OFF_SCHEMA = 12,   /* u32, INFR_POLICY_SCHEMA */
    INFR_POLICY_OFF_ARCH = 16,     /* u32 fingerprint */
    INFR_POLICY_OFF_CPUS = 20,     /* u32 fingerprint */
    INFR_POLICY_OFF_WORKERS = 24,  /* u32, the pool width the table was measured with */
    INFR_POLICY_OFF_MIN_MACS = 28, /* u64 the decision */
    INFR_POLICY_OFF_CRC = 36       /* u32 over bytes [0, 36) */
};

/* A gate above 2^44 multiply-accumulates is not a device measurement, it is a
 * wrong number: the largest convolution this library has ever measured is
 * ~4.7e8, so four orders of magnitude of headroom is already generous and
 * anything beyond it is refused rather than adopted.
 *
 * 门限超过 2^44
 * 次乘加就不像设备测量结果了，它是一个错数：本库量过的最大的卷积约 4.7e8，四个数量级
 * 的余量已经很宽，超过它的一律拒绝而不是采用。 */
#define INFR_POLICY_MAX_PLAUSIBLE_MACS ((uint64_t)1 << 44)

_Static_assert(INFR_POLICY_MIN_MACS > INFR_POLICY_MAX_MEASURED_LOSER,
               "the gate must sit above the largest convolution measured to lose");
_Static_assert(INFR_POLICY_MIN_MACS < INFR_POLICY_MIN_MEASURED_WINNER,
               "the gate must sit below the smallest convolution measured to win");
_Static_assert(INFR_POLICY_OFF_CRC == INFR_BACKEND_POLICY_BLOB_SIZE - 4U, "the CRC must be the last field of the blob");

/* The fingerprint's first half: a coarse architecture id. It exists so a blob
 * measured on an ARM SoC is not adopted by an x86 host that happens to have the
 * same CPU count -- the crossover depends on the microkernels, and those are
 * per-architecture.
 *
 * 指纹的前一半：粗粒度的架构号。它存在的意义是：在 ARM SoC 上量的 blob
 * 不会被一台核数刚好相同的 x86
 * 主机采用——交叉点取决于微内核，而微内核是按架构分的。
 *
 * 0 means "not a platform this build knows how to name". Two such hosts match
 * each other, which is the honest reading: we cannot tell them apart, and
 * pretending otherwise would be a fingerprint that lies. */
static uint32_t policy_arch(void) {
#if defined(__x86_64__) || defined(_M_X64)
    return 1U;
#elif defined(__aarch64__) || defined(_M_ARM64)
    return 2U;
#elif defined(__arm__) || defined(_M_ARM)
    return 3U;
#elif defined(__riscv) && (__riscv_xlen == 64)
    return 4U;
#elif defined(__riscv)
    return 5U;
#else
    return 0U;
#endif
}

/* The fingerprint's second half: the CPU count a pool would be created with. It
 * is deliberately the
 * **same** quantity `pthreadpool_create(0)` resolves to, because that is the
 * quantity the crossover depends on -- not the machine's core count, not the
 * cgroup quota (`sysconf` honours the affinity mask, and a quota below the mask
 * is the one case this number cannot see; that limitation is documented rather
 * than papered over, because the alternative is reading cgroup files from a
 * library).
 *
 * 指纹的后一半：创建池时会用的 CPU 数。它刻意取 `pthreadpool_create(0)`
 * 解析出的**同一个**量， 因为交叉点取决于这个量——不是机器的核心数，也不是
 * cgroup 配额（`sysconf` 认亲和掩码，配额低于
 * 掩码是它唯一看不见的情形；这条限制写出来而不是糊过去，因为另一种做法是库去读
 * cgroup 文件）。
 *
 * 0 means unknown; then a blob must also say 0 workers, and the pool falls back
 * to automatic sizing. 0 表示未知；此时 blob 的工作者也必须是
 * 0，池回到自动宽度。 */
static uint32_t policy_cpus(void) {
#if defined(_WIN32)
    SYSTEM_INFO info;
    GetSystemInfo(&info);
    return (uint32_t)info.dwNumberOfProcessors;
#else
    const long count = sysconf(_SC_NPROCESSORS_ONLN);
    return count > 0 ? (uint32_t)count : 0U;
#endif
}

static void put_u16(uint8_t *at, uint16_t value) {
    at[0] = (uint8_t)(value & 0xFFU);
    at[1] = (uint8_t)((value >> 8) & 0xFFU);
}

static void put_u32(uint8_t *at, uint32_t value) {
    for (unsigned i = 0U; i < 4U; ++i) {
        at[i] = (uint8_t)((value >> (8U * i)) & 0xFFU);
    }
}

static void put_u64(uint8_t *at, uint64_t value) {
    for (unsigned i = 0U; i < 8U; ++i) {
        at[i] = (uint8_t)((value >> (8U * i)) & 0xFFU);
    }
}

static uint16_t get_u16(const uint8_t *at) { return (uint16_t)((uint16_t)at[0] | ((uint16_t)at[1] << 8)); }

static uint32_t get_u32(const uint8_t *at) {
    uint32_t value = 0U;
    for (unsigned i = 0U; i < 4U; ++i) {
        value |= (uint32_t)at[i] << (8U * i);
    }
    return value;
}

static uint64_t get_u64(const uint8_t *at) {
    uint64_t value = 0U;
    for (unsigned i = 0U; i < 8U; ++i) {
        value |= (uint64_t)at[i] << (8U * i);
    }
    return value;
}

/**
 * @brief [en] Implements the public `infr_backend_conv2d_f32_pool_min_macs` API declared in the header.
 * @brief [zh] 实现公共头中声明的 `infr_backend_conv2d_f32_pool_min_macs` API。
 * @since 0.1.0
 * @attacher
 */
uint64_t infr_backend_conv2d_f32_pool_min_macs(void) { return s_min_macs; }

/**
 * @brief [en] Implements the public `infr_backend_conv2d_f32_use_pool` API declared in the header.
 * @brief [zh] 实现公共头中声明的 `infr_backend_conv2d_f32_use_pool` API。
 * @since 0.1.0
 * @attacher
 */
int infr_backend_conv2d_f32_use_pool(uint64_t macs) {
    /* Inclusive on purpose: a convolution that measures exactly at the gate is on
   * the winning side of the bracket, so excluding it would contradict the
   * evidence the gate came from.
   *
   * 故意取闭区间：正好落在门限上的卷积在区间里属于"赢"的一侧，把它排除会与门限的出处矛盾。
   */
    return macs >= s_min_macs ? 1 : 0;
}

/**
 * @brief [en] Implements the public `infr_backend_conv2d_f32_pool_threads` API declared in the header.
 * @brief [zh] 实现公共头中声明的 `infr_backend_conv2d_f32_pool_threads` API。
 * @since 0.1.0
 * @attacher
 */
size_t infr_backend_conv2d_f32_pool_threads(void) {
    if (s_workers != 0U) {
        return s_workers;
    }
    const uint32_t cpus = policy_cpus();
    if (cpus == 0U) {
        return INFR_POLICY_DEFAULT_WORKERS;
    }
    return cpus < (uint32_t)INFR_POLICY_DEFAULT_WORKERS ? (size_t)cpus : INFR_POLICY_DEFAULT_WORKERS;
}

/* One writer for the envelope, so `export` and `..._mint` cannot drift into two
 * formats. Every field is little-endian and written byte by byte: the blob is
 * read by tools on other hosts, so the host's byte order must not leak into it.
 *
 * 封套只有一个写者，`export` 与 `..._mint`
 * 因此不可能漂成两种格式。每个字段都是小端、逐字节写出： 这个 blob
 * 会被别的主机上的工具读，所以宿主的字节序不能漏进去。 */
static void write_blob(uint8_t *blob, uint64_t min_macs, uint32_t workers) {
    (void)memset(blob, 0, (size_t)INFR_BACKEND_POLICY_BLOB_SIZE);
    blob[INFR_POLICY_OFF_MAGIC + 0] = (uint8_t)'I';
    blob[INFR_POLICY_OFF_MAGIC + 1] = (uint8_t)'P';
    blob[INFR_POLICY_OFF_MAGIC + 2] = (uint8_t)'O';
    blob[INFR_POLICY_OFF_MAGIC + 3] = (uint8_t)'L';
    put_u16(blob + INFR_POLICY_OFF_VERSION, (uint16_t)INFR_BACKEND_POLICY_BLOB_VERSION);
    put_u16(blob + INFR_POLICY_OFF_RESERVED, 0U);
    put_u32(blob + INFR_POLICY_OFF_SIZE, (uint32_t)INFR_BACKEND_POLICY_BLOB_SIZE);
    put_u32(blob + INFR_POLICY_OFF_SCHEMA, (uint32_t)INFR_POLICY_SCHEMA);
    put_u32(blob + INFR_POLICY_OFF_ARCH, policy_arch());
    put_u32(blob + INFR_POLICY_OFF_CPUS, policy_cpus());
    put_u32(blob + INFR_POLICY_OFF_WORKERS, workers);
    put_u64(blob + INFR_POLICY_OFF_MIN_MACS, min_macs);
    put_u32(blob + INFR_POLICY_OFF_CRC, infr_container_crc32(blob, (uint32_t)INFR_POLICY_OFF_CRC));
}

/**
 * @brief [en] Implements the public `infr_backend_policy_export` API declared in the header.
 * @brief [zh] 实现公共头中声明的 `infr_backend_policy_export` API。
 * @since 0.1.0
 * @attacher
 */
size_t infr_backend_policy_export(void *buffer, size_t capacity) {
    if (buffer == NULL || capacity < (size_t)INFR_BACKEND_POLICY_BLOB_SIZE) {
        /* Asking is not an error: a caller with `NULL, 0` gets the size and can
     * allocate. 问尺寸不算错误：传 `NULL, 0` 的调用方拿到尺寸后就能分配。 */
        return (size_t)INFR_BACKEND_POLICY_BLOB_SIZE;
    }

    write_blob((uint8_t *)buffer, s_min_macs, (uint32_t)s_workers);
    return (size_t)INFR_BACKEND_POLICY_BLOB_SIZE;
}

/**
 * @brief [en] Implements the public `infr_backend_policy_mint` API declared in the header.
 * @brief [zh] 实现公共头中声明的 `infr_backend_policy_mint` API。
 * @since 0.1.0
 * @attacher
 */
infr_status infr_backend_policy_mint(uint64_t max_loser_macs, uint64_t min_winner_macs, uint64_t workers, void *buffer,
                                     size_t capacity, size_t *written) {
    if (written != NULL) {
        *written = (size_t)INFR_BACKEND_POLICY_BLOB_SIZE;
    }
    if (max_loser_macs == 0U || min_winner_macs <= max_loser_macs) {
        /* Not a measurement at all: with nothing on the losing side, or with the
     * winner below the loser, there is no interval to put a gate in. Argument
     * error, not "unsupported".
     *
     * 这根本不是一次测量：要么输家一侧是空的，要么赢家比输家还小，没有区间可以放门限。
     * 属于参数错误，而不是"不支持"。 */
        return INFR_ERR_INVALID_ARGUMENT;
    }
    if (min_winner_macs < max_loser_macs * 2U) {
        /* A gate at half the winner needs the winner to be at least twice the
     * loser; a tighter bracket has no room for that margin, and squeezing a
     * gate between two close points would claim a precision the measurement
     * does not have.
     *
     * "赢家一半"这个门限要求赢家至少是输家的两倍；更窄的区间容不下这个余量，而挤在两个相近点
     * 之间的门限会声称一个测量本身没有的精度。 */
        return INFR_ERR_UNSUPPORTED;
    }
    if (buffer == NULL || capacity < (size_t)INFR_BACKEND_POLICY_BLOB_SIZE) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    if (workers > (uint64_t)policy_cpus()) {
        /* Same rule `..._import` applies: a blob whose pool is wider than the
     * machine is a blob that came from somewhere else.
     *
     * 与 `..._import` 同一条规则：池比机器还宽的 blob，是从别处来的 blob。 */
        return INFR_ERR_UNSUPPORTED;
    }

    const uint64_t gate = min_winner_macs / 2U;
    if (gate <= max_loser_macs || gate > INFR_POLICY_MAX_PLAUSIBLE_MACS) {
        return INFR_ERR_UNSUPPORTED;
    }
    write_blob((uint8_t *)buffer, gate, (uint32_t)workers);
    return INFR_OK;
}

/**
 * @brief [en] Implements the public `infr_backend_policy_import` API declared in the header.
 * @brief [zh] 实现公共头中声明的 `infr_backend_policy_import` API。
 * @since 0.1.0
 * @attacher
 */
infr_status infr_backend_policy_import(const void *buffer, size_t length) {
    if (buffer == NULL || length != (size_t)INFR_BACKEND_POLICY_BLOB_SIZE) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    const uint8_t *blob = (const uint8_t *)buffer;

    const uint32_t crc = get_u32(blob + INFR_POLICY_OFF_CRC);
    if (crc != infr_container_crc32(blob, (uint32_t)INFR_POLICY_OFF_CRC)) {
        return INFR_ERR_UNSUPPORTED;
    }
    if (blob[0] != (uint8_t)'I' || blob[1] != (uint8_t)'P' || blob[2] != (uint8_t)'O' || blob[3] != (uint8_t)'L') {
        return INFR_ERR_UNSUPPORTED;
    }
    if (get_u16(blob + INFR_POLICY_OFF_VERSION) != (uint16_t)INFR_BACKEND_POLICY_BLOB_VERSION) {
        return INFR_ERR_UNSUPPORTED;
    }
    if (get_u16(blob + INFR_POLICY_OFF_RESERVED) != 0U) {
        return INFR_ERR_UNSUPPORTED;
    }
    if (get_u32(blob + INFR_POLICY_OFF_SIZE) != (uint32_t)INFR_BACKEND_POLICY_BLOB_SIZE) {
        return INFR_ERR_UNSUPPORTED;
    }
    if (get_u32(blob + INFR_POLICY_OFF_SCHEMA) != (uint32_t)INFR_POLICY_SCHEMA) {
        return INFR_ERR_UNSUPPORTED;
    }
    if (get_u32(blob + INFR_POLICY_OFF_ARCH) != policy_arch()) {
        return INFR_ERR_UNSUPPORTED;
    }
    const uint32_t cpus = policy_cpus();
    if (get_u32(blob + INFR_POLICY_OFF_CPUS) != cpus) {
        return INFR_ERR_UNSUPPORTED;
    }
    const uint32_t workers = get_u32(blob + INFR_POLICY_OFF_WORKERS);
    if (workers > cpus) {
        return INFR_ERR_UNSUPPORTED;
    }
    const uint64_t macs = get_u64(blob + INFR_POLICY_OFF_MIN_MACS);
    if (macs == 0U || macs > INFR_POLICY_MAX_PLAUSIBLE_MACS) {
        return INFR_ERR_UNSUPPORTED;
    }

    s_min_macs = macs;
    s_workers = (size_t)workers;
    return INFR_OK;
}

/**
 * @brief [en] Implements the public `infr_backend_policy_reset` API declared in the header.
 * @brief [zh] 实现公共头中声明的 `infr_backend_policy_reset` API。
 * @since 0.1.0
 * @attacher
 */
void infr_backend_policy_reset(void) {
    s_min_macs = INFR_POLICY_MIN_MACS;
    s_workers = 0U;
}
