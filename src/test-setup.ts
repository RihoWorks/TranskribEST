// speaker/constants.ts builds model URLs from `self.location` at import time, so importing
// anything under speaker/ outside a worker throws before a test runs. A fake origin is
// enough - nothing under test fetches, the URLs only have to parse.
//
// A property assignment, not `declare global`: the DOM lib already declares `self` as a
// Window, and redeclaring it fails the build.
const scope = globalThis as { self?: unknown };
scope.self ??= Object.assign(globalThis, { location: { href: "https://transkribest.test/worker.js" } });

export {};
