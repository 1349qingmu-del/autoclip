function configRecord(value: unknown): Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value) ? value as Record<string, unknown> : {}
}

function isStoryCut(config: Record<string, unknown>): boolean {
  const smart = configRecord(config.smart_import)
  return smart.story_cut === true || config.story_cut === true
}

/** Automatic imports stay on results while screening; older saves can still have staging set.
 * A story rough cut never has a clip plan to confirm, even when an older save left import_staging set. */
export function needsImportConfirmation(project: { settings?: unknown; processing_config?: unknown }): boolean {
  const configs = [project.settings, project.processing_config].map(configRecord)
  if (configs.some(isStoryCut)) return false
  if (configs.some(config => configRecord(config.smart_import).auto_start === true)) return false
  return configs.some(config => !!config.import_staging)
}
