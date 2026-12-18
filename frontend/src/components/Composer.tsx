import { useRef, useState, type FormEvent, type KeyboardEvent } from "react";

interface Props {
  busy: boolean;
  onSend: (question: string) => void;
  onStop: () => void;
  disabledReason?: string; // when set, the box is off and says why (for example: no documents yet)
}

const MAX = 1000; // the API's limit for a question

export function Composer({ busy, onSend, onStop, disabledReason }: Props) {
  const [text, setText] = useState("");
  const box = useRef<HTMLTextAreaElement>(null);
  const empty = text.trim() === "";

  function submit(e?: FormEvent) {
    e?.preventDefault();
    if (busy || empty || disabledReason) return;
    onSend(text);
    setText("");
    if (box.current) box.current.style.height = "auto";
  }

  function onKeyDown(e: KeyboardEvent) {
    // Enter sends, Shift+Enter makes a new line. isComposing: Enter confirms an IME candidate, not a send.
    if (e.key === "Enter" && !e.shiftKey && !e.nativeEvent.isComposing) {
      e.preventDefault();
      submit();
    }
  }

  return (
    <div className="px-4 pb-5 pt-3 sm:px-6">
      <form
        onSubmit={submit}
        className="mx-auto flex max-w-[720px] items-end gap-2.5 rounded-[20px] border border-line bg-surface py-2.5 pl-4 pr-2.5 shadow-card focus-within:border-accent focus-within:ring-4 focus-within:ring-accent/30"
      >
        <textarea
          ref={box}
          value={text}
          rows={1}
          maxLength={MAX}
          aria-label="Your question"
          disabled={!!disabledReason}
          placeholder={disabledReason ?? "Ask something about your documents…"}
          onChange={(e) => {
            setText(e.target.value);
            e.target.style.height = "auto"; // grow with the text, up to the CSS max-height
            e.target.style.height = `${e.target.scrollHeight}px`;
          }}
          onKeyDown={onKeyDown}
          className="max-h-40 min-h-[38px] flex-1 resize-none bg-transparent py-2 text-[15px] outline-none placeholder:text-muted"
        />
        {busy ? (
          <button
            type="button"
            onClick={onStop}
            aria-label="Stop"
            className="grid size-[38px] place-items-center rounded-xl border border-line bg-surface-2 text-ink transition hover:border-accent"
          >
            <span className="size-3 rounded-[3px] bg-current" aria-hidden />
          </button>
        ) : (
          <button
            type="submit"
            disabled={empty || !!disabledReason}
            aria-label="Send"
            className="grid size-[38px] place-items-center rounded-xl bg-accent text-white transition hover:scale-105 hover:bg-accent-strong disabled:cursor-not-allowed disabled:opacity-40 disabled:hover:scale-100 dark:text-page"
          >
            <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.4" strokeLinecap="round" strokeLinejoin="round" aria-hidden>
              <path d="M5 12h14m-6-6 6 6-6 6" />
            </svg>
          </button>
        )}
      </form>
      <p className="mt-2 text-center text-xs text-muted">
        <kbd className="font-mono">Enter</kbd> to send · <kbd className="font-mono">Shift</kbd> + <kbd className="font-mono">Enter</kbd> for a new line
      </p>
    </div>
  );
}
