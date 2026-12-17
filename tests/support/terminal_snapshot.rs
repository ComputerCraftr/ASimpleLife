#[cfg(all(
    any(target_os = "android", target_os = "linux"),
    any(
        target_arch = "aarch64",
        target_arch = "arm",
        target_arch = "riscv64",
        target_arch = "x86",
        target_arch = "x86_64"
    )
))]
#[path = "kernel_termios.rs"]
mod kernel_termios;
#[cfg(all(
    any(target_os = "android", target_os = "linux"),
    any(
        target_arch = "aarch64",
        target_arch = "arm",
        target_arch = "riscv64",
        target_arch = "x86",
        target_arch = "x86_64"
    )
))]
pub(super) use kernel_termios::{
    KernelTermios as TerminalSnapshot, configure_control, kernel_termios as terminal_snapshot,
};
#[cfg(not(all(
    any(target_os = "android", target_os = "linux"),
    any(
        target_arch = "aarch64",
        target_arch = "arm",
        target_arch = "riscv64",
        target_arch = "x86",
        target_arch = "x86_64"
    )
)))]
pub(super) use nix::sys::termios::{Termios as TerminalSnapshot, tcgetattr as terminal_snapshot};
