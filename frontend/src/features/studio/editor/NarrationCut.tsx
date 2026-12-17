import { useCallback, useEffect, useState } from 'react'
import { t } from '../../../i18n'
import { Btn, ProgressLine, Segmented, StatusDot, fmtDuration } from '../../../ui'
import { studioApi, errorText } from '../api'
import type { NarrationAudioMode, NarrationPlan, NarrationSegment, NarrationStyle, RoughCutOrder } from '../types'

const STYLES: NarrationStyle[] = ['suspense', 'compact_recap', 'casual', 'deep_analysis', 'custom']
const VOICES = [
  ['zh-CN-YunxiNeural', 'studio.narration.voice.yunxi'],
  ['zh-CN-XiaoxiaoNeural', 'studio.narration.voice.xiaoxiao'],
  ['zh-CN-YunjianNeural', 'studio.narration.voice.yunjian'],
  ['zh-CN-XiaoyiNeural', 'studio.narration.voice.xiaoyi'],
  ['en-US-AndrewNeural', 'studio.narration.voice.andrew'],
  ['en-US-AriaNeural', 'studio.narration.voice.aria'],
] as const

function styleLabel(style: NarrationStyle) {
  switch (style) {
    case 'suspense': return t('studio.narration.style.suspense')
    case 'compact_recap': return t('studio.narration.style.compact_recap')
    case 'casual': return t('studio.narration.style.casual')
    case 'deep_analysis': return t('studio.narration.style.deep_analysis')
    default: return t('studio.narration.style.custom')
  }
}

function modeLabel(mode: NarrationAudioMode) {
  if (mode === 'original') return t('studio.narration.mode.original')
  return t('studio.narration.mode.narration')
}

function shownMode(mode: NarrationAudioMode): 'narration' | 'original' {
  return mode === 'original' ? 'original' : 'narration'
}

const BUSY: NarrationPlan['status'][] = ['running', 'synthesizing', 'rendering']

export default function NarrationCut({
  projectId,
  duration,
  onDuration,
  order,
  onOrder,
  beatIds,
  onSeek,
}: {
  projectId: string
  duration: number
  onDuration: (value: number) => void
  order: RoughCutOrder
  onOrder: (value: RoughCutOrder) => void
  beatIds?: string[]
  onSeek?: (start: number) => void
}) {
  const [plan, setPlan] = useState<NarrationPlan | null>(null)
  const [style, setStyle] = useState<NarrationStyle>('compact_recap')
  const [stylePrompt, setStylePrompt] = useState('')
  const [voice, setVoice] = useState<string>(VOICES[0][0])
  const [speed, setSpeed] = useState(1)
  const [edits, setEdits] = useState<NarrationSegment[]>([])
  const [blurOn, setBlurOn] = useState(true)
  const [blurCustom, setBlurCustom] = useState(false)
  const [blurTop, setBlurTop] = useState(0.7)
  const [blurHeight, setBlurHeight] = useState(0.26)
  const [error, setError] = useState('')
  const [busy, setBusy] = useState('')

  const reload = useCallback(async () => {
    try {
      const next = await studioApi.narration(projectId)
      setPlan(next)
      const segments = (next.segments || []).map(segment => ({
        ...segment,
        audio_mode: shownMode(segment.audio_mode),
      }))
      if (segments.length && !BUSY.includes(next.status)) {
        setEdits(segments)
      } else if (segments.length && edits.length === 0) {
        setEdits(segments)
      }
      return next
    } catch (err) {
      setError(errorText(err))
      return null
    }
  }, [projectId, edits.length])

  useEffect(() => { void reload() }, [projectId]) // eslint-disable-line react-hooks/exhaustive-deps

  useEffect(() => {
    if (!plan || BUSY.includes(plan.status)) return
    if (plan.voice) setVoice(plan.voice)
    if (typeof plan.speed === 'number' && plan.speed > 0) setSpeed(plan.speed)
    setBlurOn(plan.blur_subtitles !== false)
    setBlurCustom(!!plan.blur_custom)
    const top = plan.blur_custom && typeof plan.blur_top === 'number'
      ? plan.blur_top
      : (plan.blur_applied_top && plan.blur_applied_top > 0 ? plan.blur_applied_top : 0.7)
    const height = plan.blur_custom && typeof plan.blur_height === 'number'
      ? plan.blur_height
      : (plan.blur_applied_height && plan.blur_applied_height > 0 ? plan.blur_applied_height : 0.26)
    setBlurTop(top)
    setBlurHeight(height)
  }, [plan])

  useEffect(() => {
    if (!plan || !BUSY.includes(plan.status)) return undefined
    const timer = window.setInterval(() => { void reload() }, 1200)
    return () => window.clearInterval(timer)
  }, [plan?.status, reload])

  const working = BUSY.includes(plan?.status || 'idle') || !!busy

  const generate = async () => {
    setBusy('plan')
    setError('')
    try {
      setEdits([])
      const next = await studioApi.startNarration(projectId, {
        style,
        style_prompt: stylePrompt.trim(),
        target_duration: Math.max(15, Math.min(1800, Math.round(duration) || 90)),
        order,
        beat_ids: beatIds,
        voice,
        speed,
        blur_subtitles: blurOn,
        blur_custom: blurCustom,
        blur_top: blurCustom ? blurTop : null,
        blur_height: blurCustom ? blurHeight : null,
      })
      setPlan(next)
    } catch (err) {
      setError(errorText(err))
    } finally {
      setBusy('')
    }
  }

  const save = async (segments = edits, choice?: { voice?: string; speed?: number }) => {
    const next = await studioApi.saveNarration(projectId, {
      segments: segments.map(segment => ({
        id: segment.id,
        text: segment.text,
        audio_mode: shownMode(segment.audio_mode),
      })),
      voice: choice?.voice ?? voice,
      speed: choice?.speed ?? speed,
      blur_subtitles: blurOn,
      blur_custom: blurCustom,
      blur_top: blurCustom ? blurTop : null,
      blur_height: blurCustom ? blurHeight : null,
    })
    setPlan(next)
    setEdits(next.segments)
    return next
  }

  const renderCut = async () => {
    setBusy('render')
    setError('')
    try {
      if (plan && edits.length && plan.status !== 'running') await save(edits)
      const next = await studioApi.renderNarration(projectId, { voice, speed })
      setPlan(next)
    } catch (err) {
      setError(errorText(err))
    } finally {
      setBusy('')
    }
  }

  const previewVoice = async () => {
    setBusy('preview')
    setError('')
    try {
      if (plan && edits.length && plan.status !== 'running') await save(edits)
      const next = await studioApi.synthesizeNarration(projectId, { voice, speed })
      setPlan(next)
    } catch (err) {
      setError(errorText(err))
    } finally {
      setBusy('')
    }
  }

  const persistChoice = (nextVoice: string, nextSpeed: number) => {
    setVoice(nextVoice)
    setSpeed(nextSpeed)
    if (!plan || !edits.length || BUSY.includes(plan.status)) return
    void save(edits, { voice: nextVoice, speed: nextSpeed }).catch(err => setError(errorText(err)))
  }

  const remove = (index: number) => {
    setEdits(prev => prev.length < 2 ? prev : prev.filter((_, itemIndex) => itemIndex !== index))
  }

  const move = (index: number, delta: number) => {
    setEdits(prev => {
      const next = prev.slice()
      const target = index + delta
      if (target < 0 || target >= next.length) return prev
      const [item] = next.splice(index, 1)
      next.splice(target, 0, item)
      return next
    })
  }

  const spoken = edits.filter(segment => segment.audio_mode !== 'original' && segment.text.trim()).map(segment => segment.text.trim())

  return (
    <div className="studio-story-cut">
      <div>
        <h3>{t('studio.narration.title')}</h3>
        <p className="studio-muted">{t('studio.narration.lead')}</p>
      </div>
      <div className="studio-field">
        {t('studio.narration.style')}
        <div className="studio-story-styles">
          <Segmented
            size="sm"
            ariaLabel={t('studio.narration.style')}
            value={style}
            options={STYLES.map(item => ({ value: item, label: styleLabel(item) }))}
            onChange={setStyle}
          />
        </div>
      </div>
      {style === 'custom' && (
        <label className="studio-field">
          {t('studio.narration.style_prompt')}
          <textarea
            rows={2}
            maxLength={2000}
            value={stylePrompt}
            placeholder={t('studio.narration.style_prompt_placeholder')}
            onChange={event => setStylePrompt(event.target.value)}
          />
        </label>
      )}
      <label className="studio-field">
        {t('studio.story_map.target_duration')}
        <span className="studio-story-duration">
          <input type="number" min={15} max={1800} value={duration} onChange={event => onDuration(Number(event.target.value))} />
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
          onChange={onOrder}
        />
      </div>
      <label className="studio-field">
        {t('studio.narration.voice')}
        <select value={voice} onChange={event => persistChoice(event.target.value, speed)}>
          {VOICES.map(([id, key]) => <option key={id} value={id}>{t(key)}</option>)}
        </select>
      </label>
      <label className="studio-field">
        {t('studio.narration.speed')}
        <span className="studio-story-duration">
          <input type="number" min={0.8} max={1.3} step={0.05} value={speed} onChange={event => persistChoice(voice, Number(event.target.value) || 1)} />
        </span>
      </label>
      <div className="studio-actions">
        <Btn variant="cta" size="sm" loading={working && plan?.status === 'running'} disabled={working} onClick={() => void generate()}>
          {t('studio.narration.generate')}
        </Btn>
      </div>
      {working && (
        <div>
          <StatusDot tone="accent" label={plan?.message || t('studio.narration.generating')} />
          <ProgressLine busy percent={plan?.progress} />
        </div>
      )}
      {plan?.status === 'failed' && plan.error && <div className="ac-empty"><b>{t('studio.narration.failed')}</b>{plan.error}</div>}
      {!!plan?.error && plan.status !== 'failed' && <p className="studio-error" role="alert">{plan.error}</p>}
      {!!plan?.quality_warning && !!plan.message && plan.status !== 'failed' && (
        <p className="studio-muted" role="status">{plan.message}</p>
      )}
      {error && <p className="studio-error" role="alert">{error}</p>}
      {!!edits.length && !working && (
        <>
          {!!spoken.length && <p className="studio-narration-script">{spoken.join('\n')}</p>}
          <div className="studio-story-list">
            {edits.map((segment, index) => (
              <div key={`${segment.beat_id}-${index}`} className="studio-story-beat">
                <div className="studio-narration-line">
                  <button type="button" className="meta" onClick={() => onSeek?.(segment.play_start || segment.start)}>
                    <span className="ac-mono">{fmtDuration(segment.start)}–{fmtDuration(segment.end)}</span>
                    {segment.quote ? ` · ${segment.quote}` : ''}
                  </button>
                  <Segmented
                    size="sm"
                    ariaLabel={t('studio.narration.mode.narration')}
                    value={shownMode(segment.audio_mode)}
                    options={[
                      { value: 'narration', label: modeLabel('narration') },
                      { value: 'original', label: modeLabel('original') },
                    ]}
                    onChange={audio_mode => setEdits(prev => prev.map((item, itemIndex) => itemIndex === index ? { ...item, audio_mode } : item))}
                  />
                  {segment.audio_mode !== 'original' && (
                    <textarea
                      rows={2}
                      maxLength={800}
                      value={segment.text}
                      placeholder={t('studio.narration.script_placeholder')}
                      onChange={event => setEdits(prev => prev.map((item, itemIndex) => itemIndex === index ? { ...item, text: event.target.value } : item))}
                    />
                  )}
                  {segment.has_audio && segment.audio_mode !== 'original' && (
                    <audio controls preload="none" src={studioApi.narrationAudio(projectId, segment.id)} />
                  )}
                </div>
                <div className="studio-story-beat-move">
                  <button type="button" aria-label={t('studio.story_map.move_up')} disabled={index === 0} onClick={() => move(index, -1)}>↑</button>
                  <button type="button" aria-label={t('studio.story_map.move_down')} disabled={index === edits.length - 1} onClick={() => move(index, 1)}>↓</button>
                  <button type="button" className="studio-narration-delete" aria-label={t('studio.narration.delete')} disabled={edits.length < 2} onClick={() => remove(index)}>{t('studio.narration.delete')}</button>
                </div>
              </div>
            ))}
          </div>
          <div className="studio-narration-blur">
            <div className="studio-narration-blur-head">
              <div>
                <b>{t('studio.narration.blur')}</b>
                <p className="studio-muted">{t('studio.narration.blur_hint')}</p>
              </div>
              <Segmented
                size="sm"
                ariaLabel={t('studio.narration.blur')}
                value={blurOn ? 'on' : 'off'}
                options={[
                  { value: 'on', label: t('studio.narration.blur_on') },
                  { value: 'off', label: t('studio.narration.blur_off') },
                ]}
                onChange={value => setBlurOn(value === 'on')}
              />
            </div>
            {blurOn && (
              <>
                <label className="studio-narration-slider">
                  {t('studio.narration.blur_position')}
                  <input
                    type="range"
                    min={0}
                    max={0.9}
                    step={0.01}
                    value={blurTop}
                    aria-label={t('studio.narration.blur_position')}
                    onChange={event => { setBlurCustom(true); setBlurTop(Number(event.target.value)) }}
                  />
                  <span className="studio-narration-slider-ends">
                    <span>{t('studio.narration.blur_higher')}</span>
                    <span>{t('studio.narration.blur_lower')}</span>
                  </span>
                </label>
                <label className="studio-narration-slider">
                  {t('studio.narration.blur_height')} {Math.round(blurHeight * 100)}%
                  <input
                    type="range"
                    min={0.06}
                    max={0.4}
                    step={0.01}
                    value={blurHeight}
                    aria-label={t('studio.narration.blur_height')}
                    onChange={event => { setBlurCustom(true); setBlurHeight(Number(event.target.value)) }}
                  />
                  <span className="studio-narration-slider-ends">
                    <span>{t('studio.narration.blur_thinner')}</span>
                    <span>{t('studio.narration.blur_thicker')}</span>
                  </span>
                </label>
                {!blurCustom && <p className="studio-muted">{t('studio.narration.blur_auto_hint')}</p>}
                {!!plan?.blur_message && <p className="studio-muted">{plan.blur_message}</p>}
                {blurCustom && (
                  <Btn variant="text" size="sm" onClick={() => {
                    setBlurCustom(false)
                    setBlurTop(plan?.blur_applied_top && plan.blur_applied_top > 0 ? plan.blur_applied_top : 0.7)
                    setBlurHeight(plan?.blur_applied_height && plan.blur_applied_height > 0 ? plan.blur_applied_height : 0.26)
                  }}>{t('studio.narration.blur_auto')}</Btn>
                )}
              </>
            )}
          </div>
          <div className="studio-actions">
            <Btn size="sm" disabled={working} onClick={() => void save().catch(err => setError(errorText(err)))}>{t('studio.narration.save')}</Btn>
            <Btn size="sm" loading={busy === 'preview'} disabled={working} onClick={() => void previewVoice()}>{t('studio.narration.preview')}</Btn>
            <Btn variant="cta" size="sm" loading={busy === 'render'} disabled={working} onClick={() => void renderCut()}>
              {t('studio.narration.render')}
            </Btn>
          </div>
        </>
      )}
      {plan?.has_video && (
        <div className="studio-narration-player">
          <p className="studio-muted">{t('studio.narration.play')}</p>
          <video key={plan.draft_id || plan.title} controls playsInline preload="metadata" src={studioApi.narrationVideo(projectId)} />
          <a href={studioApi.narrationVideo(projectId)}>{t('studio.narration.download')}</a>
        </div>
      )}
    </div>
  )
}
