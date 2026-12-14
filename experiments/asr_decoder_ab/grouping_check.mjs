// Checks that token->word grouping agrees with the text, which is the whole reason the
// grouping exists: timedWordsFor rejects a batch outright when the two disagree, and a
// rejected batch means the transcript loses measured word times for that stretch.
//
// sherpa builds result.text by concatenating the tokens, so the reference answer is
// collapseWhitespace(tokens.join("")).split(" ") - exactly what the caller counts. Both
// the old rule and the new one are run against it, so the fix can be seen to fix
// something rather than just to be different.
//
// Usage: node grouping_check.mjs

const collapseWhitespace = (text) => text.replace(/\s+/g, " ").trim();

// The rule as it shipped: a new word for every token with leading whitespace.
function groupOld(tokens) {
  const words = [];
  for (let i = 0; i < tokens.length; i += 1) {
    if (words.length === 0 || /^\s/.test(tokens[i])) {
      words.push(tokens[i].trim());
    } else {
      words[words.length - 1] += tokens[i];
    }
  }
  return words;
}

// The rule as it now is: boundaries come from whitespace in the token's content.
function groupNew(tokens) {
  const words = [];
  let startsWord = true;
  for (let i = 0; i < tokens.length; i += 1) {
    const pieces = tokens[i].split(/\s+/);
    for (let p = 0; p < pieces.length; p += 1) {
      if (p > 0 || pieces[p] === "") startsWord = true;
      if (pieces[p] === "") continue;
      if (startsWord || words.length === 0) words.push(pieces[p]);
      else words[words.length - 1] += pieces[p];
      startsWord = false;
    }
  }
  return words;
}

const cases = [
  { name: "ordinary sentence", tokens: [" Tere", " õhtust", ",", " kell", " sai", " kuus", "."] },
  { name: "word split across tokens", tokens: [" mikro", "bioo", "m", " isegi"] },
  { name: "no leading space on the first token", tokens: ["Tere", " õhtust"] },
  // The failure that costs the batch: a run of whitespace the text collapses to one space.
  { name: "whitespace-only token", tokens: [" väed", " ", " ja", " ressursid"] },
  { name: "double-space token", tokens: [" väed", "  ja", " ressursid"] },
  { name: "trailing whitespace token", tokens: [" lõpp", ".", " "] },
  { name: "leading whitespace token", tokens: [" ", " Tere", " õhtust"] },
  { name: "internal space inside one token", tokens: [" kaks sõna", " veel"] },
  { name: "everything is whitespace", tokens: [" ", "  "] }
];

let oldFails = 0;
let newFails = 0;
for (const c of cases) {
  const text = collapseWhitespace(c.tokens.join(""));
  const expected = text ? text.split(" ") : [];
  const a = groupOld(c.tokens);
  const b = groupNew(c.tokens);
  const okA = a.length === expected.length && a.every((w, i) => w === expected[i]);
  const okB = b.length === expected.length && b.every((w, i) => w === expected[i]);
  if (!okA) oldFails += 1;
  if (!okB) newFails += 1;
  console.log(`${c.name}`);
  console.log(`  text     ${JSON.stringify(expected)}`);
  console.log(`  old  ${okA ? "ok  " : "FAIL"} ${JSON.stringify(a)}`);
  console.log(`  new  ${okB ? "ok  " : "FAIL"} ${JSON.stringify(b)}`);
}
console.log(`\nold rule: ${oldFails} of ${cases.length} disagree with the text`);
console.log(`new rule: ${newFails} of ${cases.length} disagree with the text`);
process.exit(newFails === 0 ? 0 : 1);
