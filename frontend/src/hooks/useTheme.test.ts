import { act, renderHook } from "@testing-library/react";
import { describe, expect, it } from "vitest";

import { setSystemDark } from "../test/setup";
import { THEME_KEY, useTheme } from "./useTheme";

describe("useTheme", () => {
  it("follows the system setting when nothing is saved", () => {
    setSystemDark(true);
    const { result } = renderHook(() => useTheme());
    expect(result.current.theme).toBe("dark");
    expect(document.documentElement.dataset.theme).toBe("dark");
  });

  it("prefers a saved choice over the system setting", () => {
    setSystemDark(true);
    localStorage.setItem(THEME_KEY, "light");
    const { result } = renderHook(() => useTheme());
    expect(result.current.theme).toBe("light");
  });

  it("ignores a saved value it does not know", () => {
    localStorage.setItem(THEME_KEY, "purple");
    const { result } = renderHook(() => useTheme());
    expect(result.current.theme).toBe("light");
  });

  it("toggles, updates the page attribute and remembers the choice", () => {
    const { result } = renderHook(() => useTheme());
    act(() => result.current.toggle());
    expect(result.current.theme).toBe("dark");
    expect(document.documentElement.dataset.theme).toBe("dark");
    expect(localStorage.getItem(THEME_KEY)).toBe("dark");
    act(() => result.current.toggle());
    expect(localStorage.getItem(THEME_KEY)).toBe("light");
  });

  it("still works when storage is blocked", () => {
    const original = Storage.prototype.setItem;
    Storage.prototype.setItem = () => {
      throw new Error("blocked");
    };
    try {
      const { result } = renderHook(() => useTheme());
      act(() => result.current.toggle());
      expect(result.current.theme).toBe("dark");
    } finally {
      Storage.prototype.setItem = original;
    }
  });
});
