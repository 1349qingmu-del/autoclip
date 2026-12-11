const { test } = require('node:test')
const assert = require('node:assert/strict')
const fs = require('node:fs'), path = require('node:path'), ts = require('typescript')
const { runInSandbox } = require('./vm-sandbox.cjs')
const exportsObject = {}
runInSandbox(ts.transpileModule(fs.readFileSync(path.join(__dirname, '../src/features/studio/importRouting.ts'), 'utf8'), {
  compilerOptions: { module: ts.ModuleKind.CommonJS, target: ts.ScriptTarget.ES2020 },
}).outputText, { exports: exportsObject })
const { needsImportConfirmation } = exportsObject

for (const field of ['settings', 'processing_config']) {
  test(`${field}: automatic screening and interrupted older saves stay on results`, () => {
    assert.equal(needsImportConfirmation({ [field]: { import_staging: true, smart_import: { auto_start: true } } }), false)
  })
  test(`${field}: manual imports still require confirmation`, () => {
    assert.equal(needsImportConfirmation({ [field]: { import_staging: true, smart_import: { auto_start: false } } }), true)
    assert.equal(needsImportConfirmation({ [field]: { import_staging: true } }), true)
  })
}
test('completed legacy projects do not reopen import confirmation', () => {
  assert.equal(needsImportConfirmation({ settings: {}, processing_config: { import_staging: false } }), false)
})
test('a malformed auto-start value cannot bypass manual confirmation', () => {
  assert.equal(needsImportConfirmation({ processing_config: { import_staging: true, smart_import: { auto_start: 'false' } } }), true)
})
test('a story rough cut never opens the empty plan confirmation page', () => {
  // 99dfcd4c saved story cuts with import_staging set and never wrote a plan.
  const oldSave = { import_staging: true, awaiting_confirmation: false, smart_import: { auto_start: false, story_cut: true } }
  const freshSave = { import_staging: false, smart_import: { auto_start: false, story_cut: true } }
  const failedSave = { ...oldSave, studio_generation_status: 'failed' }
  assert.equal(needsImportConfirmation({ settings: oldSave, processing_config: oldSave }), false)
  assert.equal(needsImportConfirmation({ processing_config: freshSave }), false)
  assert.equal(needsImportConfirmation({ settings: failedSave, processing_config: failedSave }), false)
  assert.equal(needsImportConfirmation({ settings: { import_staging: true, story_cut: true } }), false)
})
