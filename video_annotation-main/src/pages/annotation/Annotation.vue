<template>
  <AnnotationSkeleton v-if="!annotationStore.hasVideo" />
  <q-card
    flat
    v-else
  >
    <KeyframePanel />
    <div class="row items-center justify-between q-gutter-sm q-px-md q-py-sm">
      <div class="text-subtitle1 text-weight-medium">
        {{ videoRootName }}
      </div>
      <div class="row items-center q-gutter-sm">
        <q-btn
          class="llm-analysis-btn"
          data-testid="llm-analysis-button"
          icon="auto_awesome"
          label="LLM Self-Supervised"
          :loading="llmAnalysisLoading"
          size="sm"
          unelevated
          @click="handleLoadLlmAnalysis"
        >
          <q-tooltip>
            Load generated LLM self-supervised annotations for this video.
          </q-tooltip>
        </q-btn>
        <q-btn
          outline
          icon="file_upload"
          label="Load Annotation"
          size="sm"
          @click="handleLoad"
        />
      </div>
    </div>
    <div class="row justify-center">
      <div class="col-12 col-md">
        <CanvasPanel position="left" />
      </div>
      <ControlPanel v-show="!mainStore.zoom" />
      <div
        class="col-12 col-md"
        v-show="!mainStore.zoom"
      >
        <CanvasPanel position="right" />
      </div>
    </div>
    <ActionTable v-if="preferenceStore.actions" />
    <q-dialog
      v-model="llmAnalysisDialogOpen"
      persistent
    >
      <q-card class="llm-analysis-dialog">
        <q-card-section class="row items-center justify-between q-pb-sm">
          <div>
            <div class="text-subtitle1 text-weight-medium">LLM Self-Supervised Analysis</div>
            <div class="text-caption text-grey-5">
              {{ llmAnalysisStatus }}
            </div>
          </div>
          <q-btn
            v-if="!llmAnalysisLoading"
            flat
            round
            dense
            icon="close"
            @click="llmAnalysisDialogOpen = false"
          />
        </q-card-section>
        <q-linear-progress
          v-if="llmAnalysisLoading"
          color="amber"
          indeterminate
        />
        <q-card-section>
          <div
            ref="llmConsoleRef"
            class="llm-console"
          >
            <div
              v-for="(entry, index) in llmAnalysisLogs"
              :key="index"
              :class="['llm-console-line', `llm-console-line--${entry.type}`]"
            >
              <span class="llm-console-time">{{ entry.time }}</span>
              <span
                v-if="entry.stream"
                class="llm-console-stream"
              >[{{ entry.stream }}]</span>
              <span>{{ entry.message }}</span>
            </div>
          </div>
        </q-card-section>
        <q-card-actions align="right">
          <q-btn
            v-if="!llmAnalysisLoading"
            color="amber-8"
            flat
            label="Close"
            @click="llmAnalysisDialogOpen = false"
          />
        </q-card-actions>
      </q-card>
    </q-dialog>
  </q-card>
</template>

<script setup>
import ActionTable from '~/pages/annotation/ActionTable.vue'
import CanvasPanel from '~/pages/annotation/CanvasPanel.vue'
import ControlPanel from '~/pages/annotation/ControlPanel.vue'
import { computed, nextTick, ref } from 'vue'

import { useAnnotation } from '~/hooks/annotation.js'
import utils from '~/libs/utils.js'
import { useAnnotationStore } from '~/store/annotation.js'
import { useConfigurationStore } from '~/store/configuration.js'
import { useMainStore } from '~/store/index.js'
import { usePreferenceStore } from '~/store/preference.js'

import KeyframePanel from './KeyframePanel.vue'
import AnnotationSkeleton from './components/AnnotationSkeleton.vue'

const annotationStore = useAnnotationStore()
const configurationStore = useConfigurationStore()
const preferenceStore = usePreferenceStore()
const mainStore = useMainStore()
const { handleLoad, loadAnnotation } = useAnnotation()
const llmAnalysisLoading = ref(false)
const llmAnalysisDialogOpen = ref(false)
const llmAnalysisStatus = ref('Waiting to start.')
const llmAnalysisLogs = ref([])
const llmConsoleRef = ref(null)
const LLM_ANALYSIS_RUN_PATH = '/llm-self-supervised/run'

const activeVideoFileName = computed(() => {
  const rawName = annotationStore.video.name || annotationStore.video.src || ''
  const cleanName = decodeURIComponent(rawName).split(/[\\/]/).pop() || ''
  return cleanName.split('?')[0].split('#')[0]
})

const videoRootName = computed(() => activeVideoFileName.value.replace(/\.[^/.]+$/, ''))

const llmAnalysisSlug = computed(() =>
  videoRootName.value
    .normalize('NFKD')
    .replace(/[\u0300-\u036f]/g, '')
    .replace(/[^a-zA-Z0-9]+/g, '_')
    .replace(/^_+|_+$/g, '')
    .toLowerCase()
)

const hasExistingAnnotations = computed(() => {
  return (
    annotationStore.skillAnnotationList.length > 0 ||
    Object.values(annotationStore.objectAnnotationListMap).some((items) => items.length > 0) ||
    Object.values(annotationStore.regionAnnotationListMap).some((items) => items.length > 0) ||
    Object.values(annotationStore.skeletonAnnotationListMap).some((items) => items.length > 0)
  )
})

const appendLlmLog = (message, type = 'log', stream = '') => {
  llmAnalysisLogs.value.push({
    message: String(message),
    type,
    stream,
    time: new Date().toLocaleTimeString()
  })
  if (llmAnalysisLogs.value.length > 700) {
    llmAnalysisLogs.value = llmAnalysisLogs.value.slice(-700)
  }
  nextTick(() => {
    if (llmConsoleRef.value) {
      llmConsoleRef.value.scrollTop = llmConsoleRef.value.scrollHeight
    }
  })
}

const handlePipelineEvent = (event) => {
  if (event.type === 'start') {
    llmAnalysisStatus.value = event.message || 'Pipeline started.'
    appendLlmLog(event.message || 'Pipeline started.', 'start', 'system')
  } else if (event.type === 'log') {
    appendLlmLog(event.message || '', 'log', event.stream || '')
  } else if (event.type === 'done') {
    loadAnnotation(event.annotation)
    llmAnalysisStatus.value = event.message || 'Analysis complete.'
    appendLlmLog(llmAnalysisStatus.value, 'done', 'system')
    utils.notify('LLM self-supervised analysis loaded.', 'positive')
  } else if (event.type === 'error') {
    llmAnalysisStatus.value = event.message || 'Pipeline failed.'
    appendLlmLog(llmAnalysisStatus.value, 'error', 'system')
    utils.notify(llmAnalysisStatus.value, 'negative', 0)
  }
}

const consumePipelineStream = async (response) => {
  const reader = response.body?.getReader()
  if (!reader) {
    const text = await response.text()
    text
      .split(/\r?\n/)
      .filter(Boolean)
      .forEach((line) => handlePipelineEvent(JSON.parse(line)))
    return
  }

  const decoder = new TextDecoder()
  let buffer = ''
  while (true) {
    const { done, value } = await reader.read()
    if (done) break
    buffer += decoder.decode(value, { stream: true })
    const lines = buffer.split(/\r?\n/)
    buffer = lines.pop() || ''
    for (const line of lines) {
      if (!line.trim()) continue
      handlePipelineEvent(JSON.parse(line))
    }
  }
  buffer += decoder.decode()
  if (buffer.trim()) {
    handlePipelineEvent(JSON.parse(buffer))
  }
}

const loadLlmAnalysis = async () => {
  if (!activeVideoFileName.value) {
    utils.notify('Could not infer the video filename for the LLM analysis pipeline.', 'warning')
    return
  }

  llmAnalysisDialogOpen.value = true
  llmAnalysisLoading.value = true
  llmAnalysisStatus.value = 'Starting pipeline.'
  llmAnalysisLogs.value = []
  appendLlmLog(`Queued video: ${activeVideoFileName.value}`, 'start', 'browser')
  try {
    const selectedVideoFile = window.__vidatLocalVideoFile
    const canUploadSelectedVideo =
      selectedVideoFile instanceof File && selectedVideoFile.name === activeVideoFileName.value
    const response = canUploadSelectedVideo
      ? await fetch(`${LLM_ANALYSIS_RUN_PATH}?videoFileName=${encodeURIComponent(activeVideoFileName.value)}`, {
          method: 'POST',
          headers: {
            'Content-Type': 'application/octet-stream'
          },
          body: selectedVideoFile
        })
      : await fetch(LLM_ANALYSIS_RUN_PATH, {
          method: 'POST',
          headers: {
            'Content-Type': 'application/json'
          },
          body: JSON.stringify({
            videoFileName: activeVideoFileName.value,
            videoSlug: llmAnalysisSlug.value,
            force: true
          })
        })
    if (!response.ok) {
      throw new Error(await response.text())
    }
    await consumePipelineStream(response)
  } catch (error) {
    const message = `LLM self-supervised pipeline failed: ${error.message || error}`
    llmAnalysisStatus.value = message
    appendLlmLog(message, 'error', 'browser')
    utils.notify(message, 'negative', 0)
  } finally {
    llmAnalysisLoading.value = false
  }
}

const handleLoadLlmAnalysis = () => {
  if (hasExistingAnnotations.value) {
    utils.confirm('Launch LLM self-supervised analysis? This will override current annotation data.').onOk(() => {
      loadLlmAnalysis()
    })
  } else {
    loadLlmAnalysis()
  }
}
</script>

<style lang="sass" scoped>
.llm-analysis-btn
  border: 1px solid rgba(214, 141, 31, 0.72)
  background: linear-gradient(180deg, rgba(255, 198, 87, 0.32), rgba(146, 83, 11, 0.18))
  box-shadow: inset 0 0 0 1px rgba(255, 224, 150, 0.18), 0 0 18px rgba(214, 141, 31, 0.18)
  color: #ffd991
  letter-spacing: 0

  &:hover
    background: linear-gradient(180deg, rgba(255, 202, 99, 0.42), rgba(165, 95, 16, 0.24))
    box-shadow: inset 0 0 0 1px rgba(255, 230, 168, 0.28), 0 0 22px rgba(214, 141, 31, 0.26)

:global(body.body--light) .llm-analysis-btn
  color: #563300
  border-color: rgba(160, 97, 7, 0.58)
  background: linear-gradient(180deg, rgba(255, 195, 77, 0.36), rgba(186, 111, 13, 0.15))
  box-shadow: inset 0 0 0 1px rgba(106, 62, 0, 0.08), 0 0 14px rgba(160, 97, 7, 0.12)

.llm-analysis-dialog
  width: min(920px, 92vw)
  max-width: 92vw

.llm-console
  min-height: 320px
  max-height: min(58vh, 560px)
  overflow: auto
  border: 1px solid rgba(214, 141, 31, 0.28)
  border-radius: 6px
  background: #160f05
  color: #ffd991
  font-family: Consolas, Monaco, 'Courier New', monospace
  font-size: 12px
  line-height: 1.45
  padding: 10px
  white-space: pre-wrap

.llm-console-line
  display: flex
  gap: 8px

.llm-console-line--error
  color: #ffb199

.llm-console-line--done
  color: #ffe5ad
  font-weight: 600

.llm-console-time,
.llm-console-stream
  flex: none
  color: rgba(255, 217, 145, 0.62)

:global(body.body--light) .llm-console
  background: #fff7e8
  color: #563300
  border-color: rgba(160, 97, 7, 0.32)

:global(body.body--light) .llm-console-time,
:global(body.body--light) .llm-console-stream
  color: rgba(86, 51, 0, 0.62)
</style>
