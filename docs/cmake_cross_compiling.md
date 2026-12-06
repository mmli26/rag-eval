# Cross-compiling with CMake

## Toolchain files
CMake cross-compiles through a toolchain file passed with CMAKE_TOOLCHAIN_FILE. For bare-metal targets it sets CMAKE_SYSTEM_NAME to Generic, which tells CMake there is no operating system. It names the compilers, for example arm-none-eabi-gcc, and sets architecture flags such as -mcpu=cortex-m4 -mthumb through CMAKE_C_FLAGS_INIT. Because a bare-metal test executable cannot be linked without a linker script, the toolchain file sets CMAKE_TRY_COMPILE_TARGET_TYPE to STATIC_LIBRARY so CMake's compiler checks build a library instead.

The CMAKE_FIND_ROOT_PATH_MODE variables stop find_library and find_path from picking up host libraries and headers while still finding host programs. The CMAKE_CROSSCOMPILING variable is true inside a cross build, which lets one CMakeLists.txt build firmware for the target and unit tests for the host.

## Presets
CMakePresets.json stores named configure, build, test and workflow presets in the repository, so every developer and CI job uses the same generator, toolchain file, build directory and cache variables. A workflow preset chains configure, build and test steps and runs with cmake --workflow --preset name.

## Embedded build steps
Firmware projects usually add a linker script with target_link_options, generate a map file, and run objcopy in a POST_BUILD custom command to produce a raw .bin image for flashing. CTest can run tests inside an emulator such as QEMU by calling add_test with the emulator command.
