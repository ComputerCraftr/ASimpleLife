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
    pub(crate) input_speed: u32,
    pub(crate) output_speed: u32,
}

fn read_raw(file: &File) -> io::Result<nix::libc::termios2> {
    let mut value = MaybeUninit::<nix::libc::termios2>::zeroed();
    // SAFETY: TCGETS2 writes a termios2 to this valid, zero-initialized buffer.
    let status =
        unsafe { nix::libc::ioctl(file.as_raw_fd(), nix::libc::TCGETS2, value.as_mut_ptr()) };
    if status == -1 {
        return Err(io::Error::last_os_error());
    }
    // SAFETY: successful TCGETS2 initialized all kernel-visible fields.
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
        input_speed: value.c_ispeed,
        output_speed: value.c_ospeed,
    })
}

pub(crate) fn configure_control(file: &File, control: u32) -> io::Result<()> {
    let mut value = read_raw(file)?;
    value.c_cflag = control;
    value.c_ispeed = 38_400;
    value.c_ospeed = 38_400;
    // SAFETY: TCSETS2 reads the initialized termios2 for this open PTY.
    let status = unsafe { nix::libc::ioctl(file.as_raw_fd(), nix::libc::TCSETS2, &value) };
    if status == -1 {
        return Err(io::Error::last_os_error());
    }
    Ok(())
}
