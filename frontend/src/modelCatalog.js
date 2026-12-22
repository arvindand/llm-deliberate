// Helpers for the OpenRouter model catalog served by /config/models.
// No model IDs are hardcoded here: during an outage the UI shows the last catalog
// the backend cached, or an actionable error, never a stale recommendation.

export function sortModels(models) {
  const getRank = (model) =>
    Number.isFinite(model?.openrouter_order) ? model.openrouter_order : Number.POSITIVE_INFINITY
  const getProvider = (model) => (model?.id || '').split('/')[0] || ''
  const getName = (model) => model?.name || model?.id || ''

  return [...(models || [])].sort((a, b) => {
    const aRank = getRank(a)
    const bRank = getRank(b)
    if (aRank !== bRank) return aRank - bRank

    const aProvider = getProvider(a)
    const bProvider = getProvider(b)
    if (aProvider !== bProvider) return aProvider.localeCompare(bProvider)

    return getName(a).localeCompare(getName(b))
  })
}

export function catalogError(response) {
  if (response?.available === false) {
    return response.message || 'Model automation is unavailable'
  }
  if (!response?.models?.length) {
    return response?.message || 'No models are available from OpenRouter right now. Check your connection and try again.'
  }
  return null
}
