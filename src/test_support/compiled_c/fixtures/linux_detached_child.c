
#define _POSIX_C_SOURCE 200809L
#include <sys/types.h>
#include <unistd.h>
int main(void) {
    int ready[2];
    if (pipe(ready) != 0)
        return 1;
    pid_t child = fork();
    if (child < 0)
        return 2;
    if (child == 0) {
        close(ready[0]);
        if (setsid() < 0)
            _exit(3);
        if (write(ready[1], "x", 1) != 1)
            _exit(4);
        sleep(5);
        _exit(0);
    }
    close(ready[1]);
    char byte;
    if (read(ready[0], &byte, 1) != 1)
        return 5;
    return 0;
}
