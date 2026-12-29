
#include <errno.h>
#include <spawn.h>
#include <unistd.h>
extern char **environ;
int main(void) {
    pid_t pid;
    char *args[] = {"true", 0};
    errno = 0;
    if (fork() != -1 || errno != EPERM)
        return 1;
    if (posix_spawn(&pid, "/usr/bin/true", 0, 0, args, environ) != EPERM)
        return 2;
    errno = 0;
    if (setsid() != -1 || errno != EPERM)
        return 3;
    return 0;
}
