// Preserve the original donor bytes. Only the test's mutation fragments
// follow the checkout's line endings.
pub(super) fn mutate_once(source: &str, before: &str, after: &str) -> String {
    let changed = if source.contains("\r\n") {
        source.replacen(
            &before.replace('\n', "\r\n"),
            &after.replace('\n', "\r\n"),
            1,
        )
    } else {
        source.replacen(before, after, 1)
    };
    assert_ne!(source, changed, "missing mutation target {before:?}");
    changed
}

pub(super) fn alternate_endings(source: &str) -> String {
    if source.contains("\r\n") {
        source.replace("\r\n", "\n")
    } else {
        source.replace('\n', "\r\n")
    }
}
