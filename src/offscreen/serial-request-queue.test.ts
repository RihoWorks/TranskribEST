import { describe, expect, it, vi } from "vitest";
import { SerialRequestQueue } from "./serial-request-queue";

type Item = { requestId: number; sessionId: number; value: string };

function item(requestId: number, sessionId = 1): Item {
  return { requestId, sessionId, value: `item-${requestId}` };
}

describe("SerialRequestQueue", () => {
  it("dispatches one item at a time in FIFO order", () => {
    const dispatch = vi.fn((_entry: Item) => true);
    const queue = new SerialRequestQueue<Item>(dispatch);

    queue.enqueue(item(1));
    queue.enqueue(item(2));
    queue.enqueue(item(3));

    expect(dispatch.mock.calls.map(([entry]) => entry.requestId)).toEqual([1]);
    expect(queue.complete(1, 1)?.requestId).toBe(1);
    queue.pump();
    expect(dispatch.mock.calls.map(([entry]) => entry.requestId)).toEqual([1, 2]);
    expect(queue.complete(2, 1)?.requestId).toBe(2);
    queue.pump();
    expect(dispatch.mock.calls.map(([entry]) => entry.requestId)).toEqual([1, 2, 3]);
  });

  it("ignores a stale response without releasing the active request", () => {
    const queue = new SerialRequestQueue<Item>(() => true);
    queue.enqueue(item(1, 4));

    expect(queue.complete(1, 3)).toBeUndefined();
    expect(queue.complete(2, 4)).toBeUndefined();
    expect(queue.active).toEqual(item(1, 4));
  });

  it("continues past items handled by a fallback", () => {
    const dispatched: number[] = [];
    const queue = new SerialRequestQueue<Item>((entry) => {
      dispatched.push(entry.requestId);
      return entry.requestId !== 2;
    });

    queue.enqueue(item(1));
    queue.enqueue(item(2));
    queue.enqueue(item(3));
    expect(queue.complete(1, 1)?.requestId).toBe(1);
    queue.pump();

    expect(dispatched).toEqual([1, 2, 3]);
    expect(queue.active?.requestId).toBe(3);
  });

  it("drops an item whose dispatch throws and carries on with the rest", () => {
    const warn = vi.spyOn(console, "warn").mockImplementation(() => undefined);
    const dispatched: number[] = [];
    const queue = new SerialRequestQueue<Item>((entry) => {
      if (entry.requestId === 2) {
        throw new Error("worker gone");
      }
      dispatched.push(entry.requestId);
      return true;
    });

    queue.enqueue(item(1));
    queue.enqueue(item(2));
    queue.enqueue(item(3));
    queue.complete(1, 1);
    expect(() => queue.pump()).not.toThrow();

    expect(dispatched).toEqual([1, 3]);
    expect(queue.active?.requestId).toBe(3);
    expect(warn).toHaveBeenCalledOnce();
    warn.mockRestore();
  });

  it("clears both the active request and pending work", () => {
    const dispatch = vi.fn((_entry: Item) => true);
    const queue = new SerialRequestQueue<Item>(dispatch);
    queue.enqueue(item(1));
    queue.enqueue(item(2));

    queue.clear();
    queue.pump();

    expect(queue.idle).toBe(true);
    expect(dispatch).toHaveBeenCalledTimes(1);
  });
});
