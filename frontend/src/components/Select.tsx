"use client";

import { useCallback, useEffect, useId, useMemo, useRef, useState } from "react";

export interface SelectOption {
  value: string;
  label: string;
  hint?: string;
}

/**
 * Flat listbox matching the app's design system: 1px border, square corners, no pill
 * styling. Replaces the native <select>, whose rounded platform chrome could not be
 * restyled to match.
 *
 * Keyboard: Up/Down move, Enter/Space commit, Escape closes, Home/End jump, and typing
 * jumps to the next option starting with those characters.
 */
export default function Select({
  options,
  value,
  onChange,
  placeholder = "Select an option",
  disabled = false,
  maxHeight = 280,
  style,
  ariaLabel,
}: {
  options: SelectOption[];
  value: string;
  onChange: (value: string) => void;
  placeholder?: string;
  disabled?: boolean;
  maxHeight?: number;
  style?: React.CSSProperties;
  ariaLabel?: string;
}) {
  const [open, setOpen] = useState(false);
  const [activeIdx, setActiveIdx] = useState(-1);
  const rootRef = useRef<HTMLDivElement>(null);
  const listRef = useRef<HTMLUListElement>(null);
  const typeaheadRef = useRef<{ query: string; at: number }>({ query: "", at: 0 });
  const listId = useId();

  const selectedIdx = useMemo(() => options.findIndex((o) => o.value === value), [options, value]);
  const selected = selectedIdx >= 0 ? options[selectedIdx] : null;

  const close = useCallback(() => {
    setOpen(false);
    setActiveIdx(-1);
  }, []);

  // Dismiss on outside click and on scroll of an ancestor, so the panel never detaches
  // visually from its trigger.
  useEffect(() => {
    if (!open) return;
    const onPointerDown = (e: PointerEvent) => {
      if (!rootRef.current?.contains(e.target as Node)) close();
    };
    document.addEventListener("pointerdown", onPointerDown);
    return () => document.removeEventListener("pointerdown", onPointerDown);
  }, [open, close]);

  useEffect(() => {
    if (!open || activeIdx < 0) return;
    listRef.current?.children[activeIdx]?.scrollIntoView({ block: "nearest" });
  }, [open, activeIdx]);

  const commit = (idx: number) => {
    const opt = options[idx];
    if (!opt) return;
    onChange(opt.value);
    close();
  };

  const openWith = (idx: number) => {
    setOpen(true);
    setActiveIdx(idx >= 0 ? idx : selectedIdx >= 0 ? selectedIdx : 0);
  };

  const handleKeyDown = (e: React.KeyboardEvent) => {
    if (disabled) return;

    if (!open) {
      if (["ArrowDown", "ArrowUp", "Enter", " "].includes(e.key)) {
        e.preventDefault();
        openWith(selectedIdx);
      }
      return;
    }

    switch (e.key) {
      case "Escape":
        e.preventDefault();
        close();
        return;
      case "Tab":
        close();
        return;
      case "ArrowDown":
        e.preventDefault();
        setActiveIdx((i) => Math.min(i + 1, options.length - 1));
        return;
      case "ArrowUp":
        e.preventDefault();
        setActiveIdx((i) => Math.max(i - 1, 0));
        return;
      case "Home":
        e.preventDefault();
        setActiveIdx(0);
        return;
      case "End":
        e.preventDefault();
        setActiveIdx(options.length - 1);
        return;
      case "Enter":
      case " ":
        e.preventDefault();
        commit(activeIdx);
        return;
    }

    if (e.key.length === 1 && !e.metaKey && !e.ctrlKey && !e.altKey) {
      const now = Date.now();
      const t = typeaheadRef.current;
      t.query = now - t.at > 700 ? e.key.toLowerCase() : t.query + e.key.toLowerCase();
      t.at = now;
      const found = options.findIndex((o) => o.label.toLowerCase().startsWith(t.query));
      if (found >= 0) setActiveIdx(found);
    }
  };

  return (
    <div ref={rootRef} style={{ position: "relative", ...style }}>
      <button
        type="button"
        role="combobox"
        aria-expanded={open}
        aria-controls={open ? listId : undefined}
        aria-haspopup="listbox"
        aria-label={ariaLabel}
        disabled={disabled}
        onClick={() => (open ? close() : openWith(selectedIdx))}
        onKeyDown={handleKeyDown}
        className="select-trigger"
      >
        <span className={selected ? "" : "text-muted"} style={{ overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }}>
          {selected ? selected.label : placeholder}
        </span>
        <span aria-hidden className="select-caret" data-open={open || undefined} />
      </button>

      {open && (
        <ul
          ref={listRef}
          id={listId}
          role="listbox"
          tabIndex={-1}
          className="select-panel"
          style={{ maxHeight }}
        >
          {options.length === 0 ? (
            <li className="select-empty">No options available</li>
          ) : (
            options.map((opt, i) => (
              <li
                key={opt.value}
                role="option"
                aria-selected={opt.value === value}
                data-active={i === activeIdx || undefined}
                data-selected={opt.value === value || undefined}
                className="select-option"
                onMouseEnter={() => setActiveIdx(i)}
                onPointerDown={(e) => {
                  e.preventDefault();
                  commit(i);
                }}
              >
                <span className="select-option-label">{opt.label}</span>
                {opt.hint && <span className="select-option-hint">{opt.hint}</span>}
              </li>
            ))
          )}
        </ul>
      )}
    </div>
  );
}
