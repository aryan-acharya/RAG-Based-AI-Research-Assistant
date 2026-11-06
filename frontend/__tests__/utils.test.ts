import { describe, it } from "node:test";
import assert from "node:assert/strict";
import { formatBytes, formatDate, formatScore, truncateText } from "../lib/utils.ts";

describe("Utility Functions", () => {
  describe("formatBytes", () => {
    it("formats 0 bytes correctly", () => {
      assert.equal(formatBytes(0), "0 B");
    });

    it("formats kilobytes correctly", () => {
      assert.equal(formatBytes(1024), "1 KB");
      assert.equal(formatBytes(2048), "2 KB");
    });

    it("formats megabytes with decimals correctly", () => {
      assert.equal(formatBytes(1024 * 1024), "1 MB");
      assert.equal(formatBytes(1.5 * 1024 * 1024), "1.5 MB");
    });

    it("formats large sizes correctly", () => {
      assert.equal(formatBytes(25 * 1024 * 1024), "25 MB");
    });
  });

  describe("formatDate", () => {
    it("formats ISO date string into readable text", () => {
      const formatted = formatDate("2026-11-03T18:00:00Z");
      assert.match(formatted, /2026/);
      assert.match(formatted, /Nov/);
    });

    it("handles invalid date gracefully", () => {
      assert.equal(formatDate("not-a-date"), "not-a-date");
    });
  });

  describe("formatScore", () => {
    it("formats cosine similarity decimal as percentage", () => {
      assert.equal(formatScore(0.854), "85.4%");
      assert.equal(formatScore(1.0), "100.0%");
      assert.equal(formatScore(0.0), "0.0%");
    });

    it("clamps scores outside [0, 1]", () => {
      assert.equal(formatScore(-0.5), "0.0%");
      assert.equal(formatScore(1.5), "100.0%");
    });
  });

  describe("truncateText", () => {
    it("returns original text if under length limit", () => {
      const text = "Short text.";
      assert.equal(truncateText(text, 50), text);
    });

    it("truncates text and appends ellipsis when exceeding limit", () => {
      const text = "This is a long sentence that needs to be truncated for preview purposes.";
      const truncated = truncateText(text, 20);
      assert.ok(truncated.endsWith("..."));
      assert.ok(truncated.length <= 23);
    });
  });
});

