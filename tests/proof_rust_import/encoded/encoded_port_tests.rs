mod tests {
    use crate::lowering::encoded_port::{render_decoder, render_glider_positions};

    const SOURCE: &str = crate::proof_donors::PORTS.source;
    const PARENT: &str = crate::proof_donors::PARENT.source;

    #[test]
    fn glider_import_checks_actual_seed_and_port_literals() -> Result<(), String> {
        let source = crate::proof_donors::GLIDER.source;
        let original = render_glider_positions(source, PARENT)?;
        let altered = source.replacen("(8, 8)", "(8, 9)", 1);
        assert_ne!(original, render_glider_positions(&altered, PARENT)?);
        let invalid = source.replacen("(8, 8)", "(8, 32)", 1);
        assert!(render_glider_positions(&invalid, PARENT).is_err());
        Ok(())
    }

    #[test]
    fn encoded_decoder_import_checks_structure_and_arithmetic() -> Result<(), String> {
        let original = render_decoder(SOURCE, PARENT)?;
        let rename = SOURCE
            .replace("let offset = ENCODED_CYCLE", "let sector = ENCODED_CYCLE")
            .replace("offset + i", "sector /* chart */ + i")
            .replace("try_from(offset)", "try_from(sector)");
        assert_eq!(original, render_decoder(&rename, PARENT)?);
        let shortened_guard = SOURCE.replacen("(0..4).all(|i|", "(0..3).all(|i|", 1);
        assert_ne!(shortened_guard, SOURCE);
        assert_ne!(original, render_decoder(&shortened_guard, PARENT)?);
        let out_of_bounds_guard = SOURCE.replacen("(0..4).all(|i|", "(0..5).all(|i|", 1);
        assert_ne!(out_of_bounds_guard, SOURCE);
        assert!(render_decoder(&out_of_bounds_guard, PARENT).is_err());
        let wrong_chart = SOURCE.replacen("(offset + i) % 4", "(offset + i) % 3", 1);
        assert_ne!(original, render_decoder(&wrong_chart, PARENT)?);
        let wrong_label = SOURCE.replacen("label == frame[0]", "label == frame[1]", 1);
        assert_ne!(original, render_decoder(&wrong_label, PARENT)?);
        let invalid_index = SOURCE.replacen("label == frame[0]", "label == frame[4]", 1);
        assert!(render_decoder(&invalid_index, PARENT).is_err());
        let changed_module =
            PARENT.replace("mod port_transport;", "#[cfg(any())] mod port_transport;");
        assert!(render_decoder(SOURCE, &changed_module).is_err());
        let configured = SOURCE.replacen(
            "pub(super) fn encoded_chart",
            "#[cfg(any())] pub(super) fn encoded_chart",
            1,
        );
        assert!(render_decoder(&configured, PARENT).is_err());
        Ok(())
    }
}
