import { describe, expect, it } from "vitest";
import { SerialQueue } from "./serial-queue";

const tick = () => new Promise((resolve) => setTimeout(resolve, 1));

describe("SerialQueue", () => {
  it("never lets two read-modify-write jobs interleave", async () => {
    const queue = new SerialQueue();
    let stored = 0;
    const increment = () =>
      queue.run(async () => {
        const read = stored;
        await tick();
        stored = read + 1;
      });
    await Promise.all([increment(), increment(), increment()]);
    expect(stored).toBe(3);
  });

  it("keeps going after a job fails, and fails only that job's caller", async () => {
    const queue = new SerialQueue();
    const failed = queue.run(async () => {
      throw new Error("write refused");
    });
    const next = queue.run(async () => "ran");
    await expect(failed).rejects.toThrow("write refused");
    await expect(next).resolves.toBe("ran");
  });
});
