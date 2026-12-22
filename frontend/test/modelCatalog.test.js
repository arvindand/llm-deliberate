import assert from 'node:assert/strict'
import test from 'node:test'

import { catalogError, sortModels } from '../src/modelCatalog.js'

test('keeps OpenRouter ordering without pinning any hardcoded model', () => {
  const sorted = sortModels([
    { id: 'openai/gpt-4o', openrouter_order: 5 },
    { id: 'vendor/newest', openrouter_order: 0 },
  ])

  assert.deepEqual(sorted.map(m => m.id), ['vendor/newest', 'openai/gpt-4o'])
})

test('falls back to provider and name ordering when no catalog order exists', () => {
  const input = [
    { id: 'openai/gpt-4o', name: 'GPT-4o' },
    { id: 'anthropic/zeta', name: 'Zeta' },
    { id: 'anthropic/alpha', name: 'Alpha' },
  ]

  assert.deepEqual(sortModels(input).map(m => m.id), ['anthropic/alpha', 'anthropic/zeta', 'openai/gpt-4o'])
  assert.equal(input[0].id, 'openai/gpt-4o')
})

test('reports an actionable error when the catalog is unavailable', () => {
  assert.equal(catalogError({ available: true, models: [], message: 'Catalog down, retry' }), 'Catalog down, retry')
  assert.equal(catalogError({ available: false, message: 'Key missing' }), 'Key missing')
  assert.match(catalogError({ available: true, models: [] }), /try again/)
})

test('reports no error when a catalog is available', () => {
  assert.equal(catalogError({ available: true, models: [{ id: 'vendor/model' }] }), null)
})
