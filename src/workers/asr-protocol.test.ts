import { readFileSync } from "node:fs";
import path from "node:path";
import ts from "typescript";
import { describe, expect, it } from "vitest";

const types = ts.createSourceFile(
  "asr.ts",
  readFileSync(path.resolve(__dirname, "../types/messages/asr.ts"), "utf8"),
  ts.ScriptTarget.Latest,
  true,
  ts.ScriptKind.TS
);
const worker = ts.createSourceFile(
  "sherpa-asr.worker.js",
  readFileSync(path.resolve(__dirname, "../../public/workers/sherpa-asr.worker.js"), "utf8"),
  ts.ScriptTarget.Latest,
  true,
  ts.ScriptKind.JS
);

type Variant = { required: Set<string>; allowed: Set<string> };

function variants(alias: string): Map<string, Variant> {
  const declaration = types.statements.find(
    (node): node is ts.TypeAliasDeclaration => ts.isTypeAliasDeclaration(node) && node.name.text === alias
  );
  if (!declaration || !ts.isUnionTypeNode(declaration.type)) {
    throw new Error(`${alias} must be a discriminated union`);
  }
  const result = new Map<string, Variant>();
  for (const member of declaration.type.types) {
    if (!ts.isTypeLiteralNode(member)) {
      throw new Error(`${alias} contains a non-object variant`);
    }
    const fields = member.members.filter(ts.isPropertySignature);
    const tag = fields.find((field) => field.name?.getText(types) === "type")?.type;
    if (!tag || !ts.isLiteralTypeNode(tag) || !ts.isStringLiteral(tag.literal)) {
      throw new Error(`${alias} contains a variant without a literal type`);
    }
    result.set(tag.literal.text, {
      required: new Set(fields.filter((field) => !field.questionToken).map((field) => field.name.getText(types))),
      allowed: new Set(fields.map((field) => field.name.getText(types)))
    });
  }
  return result;
}

function visit(node: ts.Node, inspect: (node: ts.Node) => void): void {
  inspect(node);
  ts.forEachChild(node, (child) => visit(child, inspect));
}

function workerCommands(): Set<string> {
  const commands = new Set<string>();
  visit(worker, (node) => {
    if (!ts.isBinaryExpression(node) || node.operatorToken.kind !== ts.SyntaxKind.EqualsEqualsEqualsToken) {
      return;
    }
    const sides = [node.left, node.right];
    const tag = sides.find(ts.isStringLiteral);
    const access = sides.find(ts.isPropertyAccessExpression);
    if (tag && access?.expression.getText(worker) === "message" && access.name.text === "type") {
      commands.add(tag.text);
    }
  });
  return commands;
}

function workerEvents(): Map<string, Array<Set<string>>> {
  const events = new Map<string, Array<Set<string>>>();
  visit(worker, (node) => {
    if (!ts.isCallExpression(node) || node.expression.getText(worker) !== "post") {
      return;
    }
    const payload = node.arguments[0];
    if (!payload || !ts.isObjectLiteralExpression(payload)) {
      throw new Error(`post must receive an object literal at ${worker.getLineAndCharacterOfPosition(node.pos).line + 1}`);
    }
    const fields = new Set<string>();
    let type: string | undefined;
    for (const field of payload.properties) {
      if (ts.isPropertyAssignment(field) || ts.isShorthandPropertyAssignment(field)) {
        const name = field.name.getText(worker);
        fields.add(name);
        if (name === "type" && ts.isPropertyAssignment(field) && ts.isStringLiteral(field.initializer)) {
          type = field.initializer.text;
        }
      }
    }
    if (!type) {
      throw new Error(`post needs a literal type at ${worker.getLineAndCharacterOfPosition(node.pos).line + 1}`);
    }
    events.set(type, [...(events.get(type) ?? []), fields]);
  });
  return events;
}

describe("classic ASR worker protocol", () => {
  it("handles exactly the commands declared for the typed offscreen sender", () => {
    expect(workerCommands()).toEqual(new Set(variants("AsrCommand").keys()));
  });

  it("reads only fields declared on ASR commands", () => {
    const allowed = new Set([...variants("AsrCommand").values()].flatMap((variant) => [...variant.allowed]));
    const read = new Set<string>();
    visit(worker, (node) => {
      if (ts.isPropertyAccessExpression(node) && node.expression.getText(worker) === "message") {
        read.add(node.name.text);
      }
    });
    expect([...read].filter((field) => !allowed.has(field))).toEqual([]);
  });

  it("posts every declared event with its required fields and no undeclared fields", () => {
    const declared = variants("AsrEvent");
    const actual = workerEvents();
    expect(new Set(actual.keys())).toEqual(new Set(declared.keys()));
    for (const [type, payloads] of actual) {
      const shape = declared.get(type)!;
      for (const fields of payloads) {
        expect({ type, missing: [...shape.required].filter((field) => !fields.has(field)) }).toEqual({ type, missing: [] });
        expect({ type, extra: [...fields].filter((field) => !shape.allowed.has(field)) }).toEqual({ type, extra: [] });
      }
    }
  });

  it("sends events only through the checked post helper", () => {
    const direct: ts.CallExpression[] = [];
    visit(worker, (node) => {
      if (ts.isCallExpression(node) && node.expression.getText(worker) === "self.postMessage") {
        direct.push(node);
      }
    });
    expect(direct).toHaveLength(1);
    expect(direct[0].arguments[0]?.getText(worker)).toBe("message");
  });
});
