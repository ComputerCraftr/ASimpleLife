use std::fs::File;
use std::io;
use std::mem::MaybeUninit;
use std::os::fd::AsRawFd;

#[derive(Debug, PartialEq, Eq)]
pub(crate) struct KernelTermios {
    input: u32,
    output: u32,
    pub(crate) control: u32,
    local: u32,
    line: u8,
    chars: Vec<u8>,
}

// Android app PTYs allow TCGETS/TCSETS, not TCGETS2/TCSETS2. Read the
// kernel flags directly so neither nix nor libc can normalize the input-baud
// bits. The fixtures use standard baud encodings, not BOTHER custom speeds.
fn read_raw(file: &File) -> io::Result<nix::libc::termios> {
    let mut value = MaybeUninit::<nix::libc::termios>::zeroed();
    // SAFETY: The zero-initialized libc struct holds the kernel TCGETS fields.
    let status =
        unsafe { nix::libc::ioctl(file.as_raw_fd(), nix::libc::TCGETS, value.as_mut_ptr()) };
    if status == -1 {
        return Err(io::Error::other(format!(
            "TCGETS: {}",
            io::Error::last_os_error()
        )));
    }
    // SAFETY: the kernel wrote the legacy fields; any extra libc fields are zero.
    Ok(unsafe { value.assume_init() })
}

pub(crate) fn kernel_termios(file: &File) -> io::Result<KernelTermios> {
    let value = read_raw(file)?;
    Ok(KernelTermios {
        input: value.c_iflag,
        output: value.c_oflag,
        control: value.c_cflag,
        local: value.c_lflag,
        line: value.c_line,
        chars: value.c_cc.to_vec(),
    })
}

pub(crate) fn configure_control(file: &File, control: u32) -> io::Result<()> {
    let mut value = read_raw(file)?;
    value.c_cflag = control;
    // SAFETY: TCSETS reads the initialized legacy termios fields for this open PTY.
    let status = unsafe { nix::libc::ioctl(file.as_raw_fd(), nix::libc::TCSETS, &value) };
    if status == -1 {
        return Err(io::Error::other(format!(
            "TCSETS: {}",
            io::Error::last_os_error()
        )));
    }
    Ok(())
}
