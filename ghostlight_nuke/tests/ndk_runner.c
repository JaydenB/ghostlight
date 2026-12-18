#include <dlfcn.h>
#include <stdio.h>
// usage: ndk_runner python DDImage plugin testlib
int main(int argc, char** argv) {
  for (int i = 1; i < argc; ++i)
    if (!dlopen(argv[i], RTLD_NOW | RTLD_GLOBAL)) { printf("FAILED %s: %s\n", argv[i], dlerror()); return 1; }
  int (*run)(void) = (int (*)(void))dlsym(RTLD_DEFAULT, "run_test");
  if (!run) { printf("no run_test\n"); return 1; }
  return run();
}
