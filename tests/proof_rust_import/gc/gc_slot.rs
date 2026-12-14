//! Projection of the suspended free-slot search onto its bitmap operations.
//! A u64 denotes its set of one-bit positions. On a nonempty word trailing_zeros
//! returns the least member. The free summary must agree with the word table.
use super::gc_reserved::method;
use syn::{Expr, Item, Stmt, parse_quote};

fn cost(file: &syn::File, name: &str) -> Result<usize, String> {
    let mut items = file.items.iter().filter_map(|i| match i {
        Item::Const(c) if c.ident == name => Some(c),
        _ => None,
    });
    let c = items.next().ok_or_else(|| format!("missing {name}"))?;
    let Expr::Lit(v) = c.expr.as_ref() else {
        return Err(name.into());
    };
    let syn::Lit::Int(n) = &v.lit else {
        return Err(name.into());
    };
    if items.next().is_some()
        || !c.attrs.is_empty()
        || !v.attrs.is_empty()
        || *c.ty != parse_quote!(usize)
        || !n.suffix().is_empty()
    {
        return Err(format!("ambiguous {name}"));
    }
    n.base10_parse().map_err(|e| e.to_string())
}

pub fn translate(source: &str) -> Result<String, String> {
    let file = syn::parse_file(source).map_err(|e| e.to_string())?;
    let validation = cost(&file, "VALIDATION_UNITS")?;
    let debit = cost(&file, "SEGMENT_UNITS")?;
    let limit = cost(&file, "MAX_SEGMENTS")?;
    if file.attrs.iter().any(|a| !a.path().is_ident("doc"))
        || (validation, debit, limit) != (32, 64, 4096)
    {
        return Err("configured or changed search bounds".into());
    }
    let capture: Expr = parse_quote!(Self {
        len: columns.len,
        segments: columns.segments.len(),
        free_slots: columns.free_slots,
        slot_revision: columns.slot_revision,
        free_epoch: columns.free_epoch,
        enabled: columns.free_index_enabled,
    });
    let initial: Expr = parse_quote!(Self {
        minimum,
        snapshot: None,
        first_segment: 0,
        first_row: 0,
        next_segment: 0,
        end_segment: 0,
        examined: 0,
        done: None,
    });
    if method(&file, "Snapshot", "capture")? != [Stmt::Expr(capture, None)]
        || method(&file, "ReusableSlotCursor", "new")? != [Stmt::Expr(initial, None)]
    {
        return Err("slot search snapshot initialization".into());
    }
    let matches: Expr = parse_quote!(
        self.len == columns.len
            && self.segments == columns.segments.len()
            && self.free_slots == columns.free_slots
            && self.slot_revision == columns.slot_revision
            && self.free_epoch == columns.free_epoch
            && self.enabled == columns.free_index_enabled
    );
    if method(&file, "Snapshot", "matches")? != [Stmt::Expr(matches, None)] {
        return Err("slot search freshness".into());
    }
    let poll = method(&file, "ReusableSlotCursor", "poll")?;
    let [
        guard,
        charge,
        init,
        done,
        Stmt::Expr(Expr::While(scan), None),
        finish,
    ] = poll
    else {
        return Err("slot poll shape".into());
    };
    if *guard
        != parse_quote!(if *budget < VALIDATION_UNITS {
            return SlotSearchPoll::Pending;
        })
        || *charge != parse_quote!(*budget -= VALIDATION_UNITS;)
        || *done
            != parse_quote!(if let Some(done) = self.done {
                return SlotSearchPoll::Complete(done);
            })
        || *finish
            != parse_quote!(if self.next_segment == self.end_segment {
                self.done = Some(None);
                SlotSearchPoll::Complete(None)
            } else {
                SlotSearchPoll::Pending
            })
        || *init
            != parse_quote!(if let Some(snapshot) = self.snapshot {
                if !snapshot.matches(columns) {
                    return SlotSearchPoll::Invalidated;
                }
            } else {
                self.snapshot = Some(Snapshot::capture(columns));
                if columns.free_slots == 0
                    || !columns.free_index_enabled
                    || columns.slot_revision.checked_add(1).is_none()
                {
                    self.done = Some(None);
                } else if let Some(start) = self
                    .minimum
                    .checked_add(1)
                    .filter(|start| *start < columns.len)
                {
                    self.first_segment = start / NODE_SEGMENT_LEN;
                    self.first_row = start % NODE_SEGMENT_LEN;
                    self.next_segment = self.first_segment;
                    self.end_segment = columns
                        .segments
                        .len()
                        .min(self.first_segment.saturating_add(MAX_SEGMENTS));
                } else {
                    self.done = Some(None);
                }
            })
    {
        return Err("slot validation or eligible interval".into());
    }
    if !scan.attrs.is_empty()
        || scan.label.is_some()
        || *scan.cond
            != parse_quote!(self.next_segment < self.end_segment && *budget >= SEGMENT_UNITS)
    {
        return Err("unbounded slot search".into());
    }
    let expected: syn::Block = parse_quote!({
        *budget -= SEGMENT_UNITS;
        let segment_index = self.next_segment;
        self.next_segment += 1;
        self.examined += 1;
        let segment = &columns.segments[segment_index];
        if segment.free_epoch != columns.free_epoch {
            continue;
        }
        let first_row = if segment_index == self.first_segment {
            self.first_row
        } else {
            0
        };
        let first_word = first_row / 64;
        let first_bit = first_row % 64;
        let first = segment.free_words[first_word] & (u64::MAX << first_bit);
        let (word, bits) = if first != 0 {
            (first_word, first)
        } else {
            let remaining =
                segment.free_summary & (u64::MAX << first_word) & !(1_u64 << first_word);
            if remaining == 0 {
                continue;
            }
            let word = usize::try_from(remaining.trailing_zeros()).or_invariant("free group index");
            (word, segment.free_words[word])
        };
        let bit = usize::try_from(bits.trailing_zeros()).or_invariant("free bit index");
        let node = node_id(segment_index * NODE_SEGMENT_LEN + word * 64 + bit);
        self.done = Some(Some(node));
        return SlotSearchPoll::Complete(Some(node));
    });
    if scan.body != expected {
        return Err("free-word bitmap scan".into());
    }
    Ok(format!(
        r#"definition rust_slot_probe_budget :: "nat \<Rightarrow> nat \<Rightarrow> nat" where
  "rust_slot_probe_budget b n = min (min n {limit}) ((b - {validation}) div {debit})"
definition rust_slot_pick :: "(nat \<Rightarrow> nat \<Rightarrow> bool) \<Rightarrow> (nat \<Rightarrow> bool) \<Rightarrow> nat \<Rightarrow> nat \<Rightarrow> (nat \<times> nat) option" where
  "rust_slot_pick free summary w k =
    (if \<exists>b. free w b \<and> k \<le> b then Some (w, LEAST b. free w b \<and> k \<le> b)
     else if \<exists>v. summary v \<and> w < v then
       (let v = (LEAST v. summary v \<and> w < v) in Some (v, LEAST b. free v b))
     else None)"
"#
    ))
}

/// The outer search is restricted to 4096 physical segments starting at the
/// segment containing minimum + 1. Bitmap faithfulness remains an assumption.
pub fn translate_window(source: &str, arena: &str) -> Result<String, String> {
    translate(source)?;
    let file = syn::parse_file(arena).map_err(|e| e.to_string())?;
    let mut shift = file.items.iter().filter_map(|item| match item {
        Item::Const(c) if c.ident == "NODE_SEGMENT_SHIFT" => Some(c),
        _ => None,
    });
    let mut len = file.items.iter().filter_map(|item| match item {
        Item::Const(c) if c.ident == "NODE_SEGMENT_LEN" => Some(c),
        _ => None,
    });
    let (Some(shift), None, Some(len), None) = (shift.next(), shift.next(), len.next(), len.next())
    else {
        return Err("missing or ambiguous arena segment geometry".into());
    };
    let expected_shift: syn::ItemConst = parse_quote!(
        pub(super) const NODE_SEGMENT_SHIFT: usize = 12;
    );
    let expected_len: syn::ItemConst = parse_quote!(
        pub(super) const NODE_SEGMENT_LEN: usize = 1 << NODE_SEGMENT_SHIFT;
    );
    if *shift != expected_shift || *len != expected_len {
        return Err("changed arena segment geometry".into());
    }
    Ok(r#"definition rust_slot_first_segment :: "nat \<Rightarrow> nat" where
  "rust_slot_first_segment minimum = (minimum + 1) div 4096"
definition rust_slot_window_end :: "nat \<Rightarrow> nat \<Rightarrow> nat" where
  "rust_slot_window_end first segments = min segments (first + 4096)"
fun rust_slot_scan :: "(nat \<Rightarrow> bool) \<Rightarrow> nat \<Rightarrow> nat \<Rightarrow> nat option" where
  "rust_slot_scan hit first 0 = None" |
  "rust_slot_scan hit first (Suc n) = (if hit first then Some first else rust_slot_scan hit (Suc first) n)"
definition rust_slot_progress :: "nat \<Rightarrow> nat \<Rightarrow> nat \<Rightarrow> nat" where
  "rust_slot_progress next stop polls = min stop (next + 63 * polls)"
"#.into())
}

#[cfg(test)]
mod tests {
    use super::translate_window;

    #[test]
    fn bounded_window_rejects_source_and_geometry_mutations() -> Result<(), String> {
        let slot = include_str!("../../../src/hashlife/arena/slot_search.rs");
        let arena = include_str!("../../../src/hashlife/arena.rs");
        let term = translate_window(slot, arena)?;
        assert!(term.contains("definition rust_slot_window_end"));
        for (before, after) in [
            (
                ".minimum\n                .checked_add(1)",
                ".minimum\n                .checked_add(0)",
            ),
            ("self.next_segment += 1;", "self.next_segment += 2;"),
            ("segment.free_epoch != columns.free_epoch", "false"),
            (
                "self.first_segment.saturating_add(MAX_SEGMENTS)",
                "self.first_segment.saturating_add(1)",
            ),
            ("*budget -= SEGMENT_UNITS;", "*budget -= 1;"),
        ] {
            let before = before.replace('\n', if slot.contains("\r\n") { "\r\n" } else { "\n" });
            let after = after.replace('\n', if slot.contains("\r\n") { "\r\n" } else { "\n" });
            let changed = slot.replacen(&before, &after, 1);
            assert_ne!(changed, slot);
            assert!(translate_window(&changed, arena).is_err());
        }
        let changed = arena.replacen(
            "NODE_SEGMENT_SHIFT: usize = 12",
            "NODE_SEGMENT_SHIFT: usize = 11",
            1,
        );
        assert_ne!(changed, arena);
        assert!(translate_window(slot, &changed).is_err());
        Ok(())
    }
}
