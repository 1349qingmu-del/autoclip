import { useCallback, useEffect, useMemo, useState } from 'react'
import { t } from '../../../i18n'
import { Btn, Segmented, StatusDot, fmtDuration } from '../../../ui'
import { studioApi, errorText } from '../api'
import type { Draft, RoughCutOrder, StoryBeat, StoryBeatRole, StoryMap } from '../types'
import NarrationCut from './NarrationCut'

function roleLabel(role: string) {
  switch (role as StoryBeatRole) {
    case 'hook': return t('studio.story_map.role.hook')
    case 'setup': return t('studio.story_map.role.setup')
    case 'rising': return t('studio.story_map.role.rising')
    case 'turn': return t('studio.story_map.role.turn')
    case 'climax': return t('studio.story_map.role.climax')
    case 'falling': return t('studio.story_map.role.falling')
    case 'resolution': return t('studio.story_map.role.resolution')
    case 'aside': return t('studio.story_map.role.aside')
    default: return role
  }
}

function actLabel(act: StoryBeat['act']) {
  if (act === 'act1') return t('studio.story_map.act1')
  if (act === 'act3') return t('studio.story_map.act3')
  return t('studio.story_map.act2')
}

export default function StoryMapPanel({
  projectId,
  onSeek,
  onDraft,
  preparing = false,
  preparingLabel = '',
}: {
  projectId: string
  onSeek?: (beat: StoryBeat) => void
  onDraft?: (draft: Draft) => void
  preparing?: boolean
  preparingLabel?: string
}) {
  const [map, setMap] = useState<StoryMap | null>(null)
  const [loading, setLoading] = useState(true)
  const [busy, setBusy] = useState<'map' | 'cut' | ''>('')
  const [error, setError] = useState('')
  const [view, setView] = useState<'time' | 'importance'>('time')
  const [focus, setFocus] = useState<'all' | 'hot'>('all')
  const [query, setQuery] = useState('')
  const [copied, setCopied] = useState(false)
  const [order, setOrder] = useState<RoughCutOrder>('chronological')
  const [duration, setDuration] = useState(90)
  const [instruction, setInstruction] = useState('')
  const [customIds, setCustomIds] = useState<string[]>([])

  const reload = useCallback(async () => {
    try {
      const next = await studioApi.storyMap(projectId)
      setMap(next)
      setError('')
      return next
    } catch (err) {
      setError(errorText(err))
      return null
    } finally {
      setLoading(false)
    }
  }, [projectId])

  useEffect(() => {
    setLoading(true)
    void reload()
  }, [reload])

  useEffect(() => {
    if (map?.status !== 'running') return undefined
    const timer = window.setInterval(() => { void reload() }, 1200)
    return () => window.clearInterval(timer)
  }, [map?.status, reload])

  const beatKey = map?.beats?.map(beat => beat.id).join('|') || ''
  useEffect(() => {
    const ids = beatKey ? beatKey.split('|') : []
    setCustomIds(prev => {
      const kept = prev.filter(id => ids.includes(id))
      if (kept.length === ids.length && kept.length === prev.length) return prev
      return [...kept, ...ids.filter(id => !kept.includes(id))]
    })
  }, [beatKey])

  const beats = map?.beats || []
  const byId = useMemo(() => new Map(beats.map(beat => [beat.id, beat])), [beats])
  const hot = (beat: StoryBeat) => beat.importance >= 0.7 || beat.role === 'hook' || beat.role === 'turn' || beat.role === 'climax'
  const hotBeats = useMemo(() => {
    const picked = (map?.highlights || []).map(id => byId.get(id)).filter((beat): beat is StoryBeat => !!beat)
    const list = picked.length ? picked : beats.filter(hot)
    return [...list].sort((a, b) => b.importance - a.importance || a.start - b.start).slice(0, 8)
  }, [beats, byId, map?.highlights])
  const shown = useMemo(() => {
    const needle = query.trim().toLowerCase()
    const people = (map?.characters || []).map(person => `${person.name} ${person.description || ''}`).join(' ')
    const match = (beat: StoryBeat) => {
      if (focus === 'hot' && !hot(beat)) return false
      if (!needle) return true
      const blob = `${beat.summary} ${beat.key_quote} ${(beat.highlights || []).join(' ')} ${people}`.toLowerCase()
      return blob.includes(needle)
    }
    if (order === 'custom') {
      return customIds.map(id => byId.get(id)).filter((beat): beat is StoryBeat => !!beat).filter(match)
    }
    const copy = beats.filter(match)
    if (view === 'importance') copy.sort((a, b) => b.importance - a.importance || a.start - b.start)
    else copy.sort((a, b) => a.start - b.start)
    return copy
  }, [beats, byId, customIds, focus, map?.characters, order, query, view])

  const notes = useMemo(() => {
    if (!map) return ''
    const lines = [`# ${map.logline || t('studio.story_map.title')}`, '']
    if (map.core_conflict) lines.push(`${t('studio.story_map.conflict')}：${map.core_conflict}`, '')
    if (map.characters?.length) {
      lines.push(`## ${t('studio.story_map.characters')}`)
      for (const person of map.characters) {
        lines.push(`- ${person.name}${person.description ? `：${person.description}` : ''}`)
      }
      lines.push('')
    }
    lines.push(`## ${t('studio.story_map.timeline')}`)
    for (const beat of [...beats].sort((a, b) => a.start - b.start)) {
      const tags = (beat.highlights || []).join(' / ')
      lines.push(`- ${fmtDuration(beat.start)}–${fmtDuration(beat.end)} ${roleLabel(beat.role)}：${beat.summary}`)
      if (tags) lines.push(`  ${tags}`)
      if (beat.key_quote) lines.push(`  > ${beat.key_quote}`)
    }
    return lines.join('\n')
  }, [beats, map])

  const copyNotes = async () => {
    try {
      await navigator.clipboard.writeText(notes)
      setCopied(true)
      window.setTimeout(() => setCopied(false), 1600)
    } catch {
      setCopied(false)
    }
  }

  const exportNotes = () => {
    const blob = new Blob([notes], { type: 'text/markdown;charset=utf-8' })
    const url = URL.createObjectURL(blob)
    const link = document.createElement('a')
    link.href = url
    link.download = '拉片笔记.md'
    link.click()
    URL.revokeObjectURL(url)
  }

  const moveCustom = (index: number, delta: number) => {
    setCustomIds(prev => {
      const next = prev.slice()
      const target = index + delta
      if (target < 0 || target >= next.length) return prev
      const [item] = next.splice(index, 1)
      next.splice(target, 0, item)
      return next
    })
  }

  const analyze = async () => {
    setBusy('map')
    setError('')
    try {
      const started = await studioApi.startStoryMap(projectId)
      setMap(started)
    } catch (err) {
      setError(errorText(err))
    } finally {
      setBusy('')
    }
  }

  const generate = async () => {
    setBusy('cut')
    setError('')
    try {
      const draft = await studioApi.roughCut(projectId, {
        target_duration: Math.max(15, Math.min(1800, Math.round(duration) || 90)),
        order,
        instruction: instruction.trim(),
        beat_ids: order === 'custom' ? customIds : undefined,
        title: map?.logline?.slice(0, 80) || '',
      })
      onDraft?.(draft)
    } catch (err) {
      setError(errorText(err))
    } finally {
      setBusy('')
    }
  }

  const running = map?.status === 'running' || busy === 'map'
  const ready = map?.status === 'completed' && beats.length > 0

  return (
    <div className="studio-story">
      {preparing && <StatusDot tone="accent" label={preparingLabel || t('正在生成字幕')} />}
      <div className="studio-story-head">
        <div>
          <h3>{t('studio.story_map.title')}</h3>
          <p>{t('studio.story_map.lead')}</p>
        </div>
        <Btn variant="cta" size="sm" loading={running} disabled={running || preparing} onClick={() => void analyze()}>
          {t('studio.story_map.analyze')}
        </Btn>
      </div>

      {running && <StatusDot tone="accent" label={t('studio.story_map.running')} />}
      {map?.status === 'failed' && map.error && <div className="ac-empty"><b>{t('studio.story_map.failed')}</b>{map.error}</div>}
      {error && <p className="studio-error" role="alert">{error}</p>}
      {!preparing && !loading && !running && !ready && map?.status !== 'failed' && (
        <div className="ac-empty"><b>{t('studio.story_map.empty')}</b></div>
      )}

      {ready && (
        <>
          <p className="studio-story-step">{t('studio.story_map.step1')}</p>
          <section className="studio-story-card">
            <h4>{t('studio.story_map.overview')}</h4>
            {map?.logline && <p className="studio-story-logline">{map.logline}</p>}
            {map?.core_conflict && (
              <p className="studio-story-conflict"><span>{t('studio.story_map.conflict')}</span>{map.core_conflict}</p>
            )}
            {!!map?.characters?.length && (
              <p className="studio-story-people">
                {map.characters.map(person => (
                  <span key={person.name}>{person.name}{person.description ? ` · ${person.description}` : ''}</span>
                ))}
              </p>
            )}
            <p className="studio-muted">
              {t('studio.story_map.span', { duration: fmtDuration(map?.duration_sec || beats[beats.length - 1]?.end || 0), count: beats.length })}
            </p>
          </section>
          {!!hotBeats.length && (
            <section className="studio-story-card">
              <h4>{t('studio.story_map.hot')}</h4>
              <div className="studio-story-pills">
                {hotBeats.map(beat => (
                  <button key={beat.id} type="button" className="studio-story-pill" onClick={() => onSeek?.(beat)}>
                    <span className="ac-mono">{fmtDuration(beat.start)}</span>
                    <span>{beat.summary}</span>
                  </button>
                ))}
              </div>
            </section>
          )}
          <div className="studio-story-tools">
            <Segmented
              size="sm"
              ariaLabel={t('studio.story_map.timeline')}
              value={focus}
              options={[
                { value: 'all', label: t('studio.story_map.filter_all') },
                { value: 'hot', label: t('studio.story_map.filter_hot') },
              ]}
              onChange={setFocus}
            />
            <input
              className="studio-story-search"
              value={query}
              placeholder={t('studio.story_map.search')}
              onChange={event => setQuery(event.target.value)}
            />
            <Btn size="sm" onClick={() => void copyNotes()}>{copied ? t('studio.story_map.copied') : t('studio.story_map.copy')}</Btn>
            <Btn size="sm" onClick={exportNotes}>{t('studio.story_map.export')}</Btn>
          </div>
          {order !== 'custom' && (
            <div className="studio-story-switch">
              <Segmented
                size="sm"
                ariaLabel={t('studio.story_map.title')}
                value={view}
                options={[
                  { value: 'time', label: t('studio.story_map.chronological') },
                  { value: 'importance', label: t('studio.story_map.by_importance') },
                ]}
                onChange={setView}
              />
            </div>
          )}
          <h4 className="studio-story-table-title">{t('studio.story_map.timeline')}</h4>
          {!shown.length && <p className="studio-muted">{t('studio.story_map.no_match')}</p>}
          <div className="studio-story-list">
            {shown.map((beat, index) => {
              const causes = beat.caused_by.map(id => byId.get(id)?.summary).filter(Boolean)
              const leads = beat.cause_of.map(id => byId.get(id)?.summary).filter(Boolean)
              return (
                <div key={beat.id} className="studio-story-beat">
                  <button type="button" className="studio-story-beat-main" onClick={() => onSeek?.(beat)}>
                    <span className="meta">
                      <span className="ac-mono">{fmtDuration(beat.start)}–{fmtDuration(beat.end)}</span>
                      <span className="dot"> · </span>
                      {actLabel(beat.act)}
                      <span className="dot"> · </span>
                      {roleLabel(beat.role)}
                      <span className="dot"> · </span>
                      <span className="ac-mono">{beat.importance.toFixed(2)}</span>
                    </span>
                    <b>{beat.summary}</b>
                    {!!beat.highlights?.length && <p>{beat.highlights.join(' · ')}</p>}
                    {beat.key_quote && <p>{t('studio.story_map.key_quote')} · {beat.key_quote}</p>}
                    {!!causes.length && <p>{t('studio.story_map.caused_by')} · {causes.join(' · ')}</p>}
                    {!!leads.length && <p>{t('studio.story_map.causes')} · {leads.join(' · ')}</p>}
                  </button>
                  {order === 'custom' && (
                    <div className="studio-story-beat-move">
                      <button type="button" aria-label={t('studio.story_map.move_up')} disabled={index === 0} onClick={() => moveCustom(index, -1)}>↑</button>
                      <button type="button" aria-label={t('studio.story_map.move_down')} disabled={index === shown.length - 1} onClick={() => moveCustom(index, 1)}>↓</button>
                    </div>
                  )}
                </div>
              )
            })}
          </div>

          <p className="studio-story-step">{t('studio.story_map.step2')}</p>
          <NarrationCut
            projectId={projectId}
            duration={duration}
            order={order}
            beatIds={order === 'custom' ? customIds : undefined}
            onSeek={start => onSeek?.({ id: 'narration', act: 'act2', role: 'rising', summary: '', key_quote: '', start, end: start + 1, cause_of: [], caused_by: [], importance: 0 })}
          />
          <div className="studio-story-cut">
            <h3>{t('studio.story_map.rough_cut')}</h3>
            <label className="studio-field">
              {t('studio.story_map.target_duration')}
              <span className="studio-story-duration">
                <input
                  type="number"
                  min={15}
                  max={1800}
                  value={duration}
                  onChange={event => setDuration(Number(event.target.value))}
                />
                <span className="ac-unit">{t('studio.story_map.seconds')}</span>
              </span>
            </label>
            <div className="studio-field">
              {t('studio.story_map.order')}
              <Segmented
                size="sm"
                ariaLabel={t('studio.story_map.order')}
                value={order}
                options={[
                  { value: 'chronological', label: t('studio.story_map.order_time') },
                  { value: 'cold_open', label: t('studio.story_map.order_cold') },
                  { value: 'custom', label: t('studio.story_map.order_custom') },
                ]}
                onChange={setOrder}
              />
            </div>
            <label className="studio-field">
              {t('studio.story_map.instruction')}
              <textarea
                rows={2}
                maxLength={2000}
                value={instruction}
                placeholder={t('studio.story_map.instruction_placeholder')}
                onChange={event => setInstruction(event.target.value)}
              />
            </label>
            <Btn variant="cta" loading={busy === 'cut'} disabled={busy === 'cut' || running} onClick={() => void generate()}>
              {t('studio.story_map.generate')}
            </Btn>
          </div>
        </>
      )}
    </div>
  )
}
