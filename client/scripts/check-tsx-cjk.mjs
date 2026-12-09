import ts from 'typescript';
import { readFileSync, readdirSync, statSync } from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const cjk = /[\u4e00-\u9fff]/;
const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../src');

function walk(dir, out = []) {
  for (const name of readdirSync(dir)) {
    const file = path.join(dir, name);
    if (statSync(file).isDirectory()) walk(file, out);
    else if (file.endsWith('.tsx') && !file.split(path.sep).includes('i18n')) out.push(file);
  }
  return out;
}

const hits = [];
for (const file of walk(root)) {
  const text = readFileSync(file, 'utf8');
  const source = ts.createSourceFile(file, text, ts.ScriptTarget.Latest, true, ts.ScriptKind.TSX);
  const visit = (node) => {
    const line = source.getLineAndCharacterOfPosition(node.getStart(source)).line + 1;
    const rel = path.relative(path.resolve(root, '..'), file);
    if ((ts.isStringLiteral(node) || ts.isNoSubstitutionTemplateLiteral(node)) && cjk.test(node.text)) {
      hits.push(`${rel}:${line}: ${JSON.stringify(node.text).slice(0, 120)}`);
    } else if (ts.isTemplateExpression(node) && cjk.test(node.getText(source))) {
      hits.push(`${rel}:${line}: ${node.getText(source).replace(/\s+/g, ' ').slice(0, 120)}`);
    } else if (ts.isJsxText(node) && cjk.test(node.getText(source)) && node.getText(source).trim()) {
      hits.push(`${rel}:${line}: ${node.getText(source).trim().replace(/\s+/g, ' ').slice(0, 120)}`);
    }
    ts.forEachChild(node, visit);
  };
  visit(source);
}

if (hits.length) {
  console.error(`CJK copy in client/src tsx (${hits.length}). Move it into client/src/i18n/locales.`);
  for (const hit of hits) console.error(hit);
  process.exit(1);
}
console.log('No CJK string literals or JSX text in client/src tsx files.');
