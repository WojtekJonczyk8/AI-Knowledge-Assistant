import { useCallback, useEffect, useState } from "react";

export type Theme = "light" | "dark";

// Same key as the inline script in index.html, which applies the theme before the first paint.
export const THEME_KEY = "ka-theme";

function systemTheme(): Theme {
  return window.matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light";
}

function savedTheme(): Theme | null {
  try {
    const value = localStorage.getItem(THEME_KEY);
    return value === "light" || value === "dark" ? value : null;
  } catch {
    return null; // storage can be blocked (private mode, strict settings): the theme just is not remembered
  }
}

/** The current theme and a toggle. A saved choice wins; otherwise the system setting is followed. */
export function useTheme() {
  const [theme, setTheme] = useState<Theme>(() => savedTheme() ?? systemTheme());

  // The attribute is what the CSS (and Tailwind's `dark:` variant) reacts to.
  useEffect(() => {
    document.documentElement.dataset.theme = theme;
  }, [theme]);

  const toggle = useCallback(() => {
    const next: Theme = theme === "dark" ? "light" : "dark";
    setTheme(next);
    try {
      localStorage.setItem(THEME_KEY, next);
    } catch {
      /* not remembered, see above */
    }
  }, [theme]);

  return { theme, toggle };
}
