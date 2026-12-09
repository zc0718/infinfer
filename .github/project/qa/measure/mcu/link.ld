/*!
 * @ingroup qa_measure
 * @file
 * @brief [en] Linker script for the bare-metal instruction bench on `mps2-an386`.
 * @brief [zh] 裸机指令基准在 `mps2-an386` 上的链接脚本。
 *
 * @note [en] The board is CMSDK: 4 MB of code space at 0x00000000 and 4 MB of RAM at 0x20000000.
 *       Two details are not optional. `.vectors` must be the **first** thing at address 0, because
 *       M-profile reads the initial stack pointer and the reset vector from there before any code
 *       runs. And `end`/`__end__` must exist, because newlib's `_sbrk` (pulled in by `nosys`) is
 *       written against them; without the symbols the link fails with `undefined reference to end`,
 *       which is what the first attempt did.
 *
 * @note [zh] 这块板是 CMSDK：0x00000000 起 4 MB 代码区，0x20000000 起 4 MB RAM。有两处不是可选项。
 *       `.vectors` 必须是地址 0 处的**第一件**东西，因为 M-profile 在任何代码运行之前就从那里读
 *       初始栈指针与复位向量。而 `end`/`__end__` 必须存在，因为 newlib 的 `_sbrk`（由 `nosys`
 *       带进来）是按它们写的；没有这两个符号，链接会以 `undefined reference to end` 失败——第一次
 *       尝试正是这样。
 * @since 0.1.0
 */

MEMORY
{
    FLASH (rx)  : ORIGIN = 0x00000000, LENGTH = 4M
    RAM   (rwx) : ORIGIN = 0x20000000, LENGTH = 4M
}

ENTRY(reset_handler)

SECTIONS
{
    .vectors : { KEEP(*(.vectors)) } > FLASH
    .text    : { *(.text*) *(.rodata*) } > FLASH
    .data    : { *(.data*) } > RAM AT > FLASH
    .bss     : { *(.bss*) *(COMMON) } > RAM

    . = ALIGN(8);
    end = .;
    __end__ = .;
    _stack_top = ORIGIN(RAM) + LENGTH(RAM);
}
