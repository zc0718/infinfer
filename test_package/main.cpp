/*! @file
 * @brief [en] What a consumer of the packaged library needs to know: the headers are visible, the
 * library links, and the registry initialises.
 * @brief [zh] 打包后的库对一个使用者的最低承诺：头文件可见、库能链上、注册表能初始化。
 *
 * @note [en] The template shipped a demonstration here -- it called its own sample helpers and
 * printed their output. Those helpers lived in the template's `cpptest.cpp` / `ctest.c`, which are
 * gone; what remains is the part a consumer package actually performs, and anything beyond it
 * duplicates `test/unit`.
 * @note [zh] 模板在这里放的是演示——调用它自己的示例函数并打印结果。那些函数住在模板的
 * `cpptest.cpp` / `ctest.c` 里，已经删掉了；留下的是一个消费者包真正会做的事，再多就是重复
 * `test/unit`。
 * @since 0.1.0
 */

#include <cstdio>

#include <infinfer/infinfer.h>

int main() {
    if (infr_kernel_init() != INFR_OK) {
        std::fprintf(stderr, "infr_kernel_init failed\n");
        return 1;
    }
    float buffer[4] = {0.0F, 0.0F, 0.0F, 0.0F};
    const uint32_t dims[1] = {4U};
    infr_shape shape{};
    if (infr_shape_init(&shape, 1U, dims) != INFR_OK) {
        std::fprintf(stderr, "infr_shape_init failed\n");
        return 1;
    }
    infr_tensor tensor{};
    if (infr_tensor_init(&tensor, buffer, INFR_DTYPE_F32, &shape) != INFR_OK) {
        std::fprintf(stderr, "infr_tensor_init failed\n");
        return 1;
    }
    std::printf("infinfer package smoke: %u element(s)\n", static_cast<unsigned>(tensor.shape.elem_count));
    return 0;
}
