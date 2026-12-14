// Async-correctness only. tsc already carries strict, noUnusedLocals and
// noUnusedParameters; what it cannot see is a Promise dropped on the floor - the exact
// shape of half this project's cross-boundary bugs, where a storage write or a worker
// round-trip silently never happened. These three rules are the machine check for that
// class, and nothing else is enforced: comment and naming style stay a judgement.
//
// A deliberate fire-and-forget is written `void doThing()`, which is already the house
// idiom - the rule blesses it.
import tseslint from "typescript-eslint";

export default tseslint.config({
  files: ["src/**/*.ts"],
  extends: [],
  languageOptions: {
    parser: tseslint.parser,
    parserOptions: {
      projectService: true,
      tsconfigRootDir: import.meta.dirname
    }
  },
  plugins: {
    "@typescript-eslint": tseslint.plugin
  },
  rules: {
    "@typescript-eslint/no-floating-promises": "error",
    "@typescript-eslint/no-misused-promises": "error",
    "@typescript-eslint/await-thenable": "error"
  }
});
