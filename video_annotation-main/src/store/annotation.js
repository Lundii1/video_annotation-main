import deepClone from 'lodash.clonedeep'
import { defineStore } from 'pinia'
import { computed, reactive, toRefs, watch } from 'vue'

import { ActionAnnotation, ObjectAnnotation, RegionAnnotation, SkeletonAnnotation } from '~/libs/annotationlib.js'
import utils from '~/libs/utils.js'
import { useMainStore } from '~/store/index.js'
import { usePreferenceStore } from '~/store/preference.js'

const DEFAULT_ANNOTATION = {
  video: {
    src: undefined,
    fps: undefined,
    frames: undefined,
    duration: undefined,
    height: undefined,
    width: undefined,
    name: undefined,
    originalFrames: undefined
  },

  objectAnnotationListMap: {},
  regionAnnotationListMap: {},
  skeletonAnnotationListMap: {},
  skillAnnotationList: [],
  bboxOverlayData: {},
  bboxOverlayEnabled: true,
  selectedPerson: null,

  leftCurrentFrame: 0,
  rightCurrentFrame: 0,
  keyframeList: [],
  mode: 'action', 
  skeletonTypeId: 0,

  priorityQueue: [],
  backendQueue: [],
  cachedFrameList: [],
  isCaching: false,

  delMode: false,
  copyMode: false,
  addPointMode: false,
  delPointMode: false,
  indicatingMode: false,

  currentSortedActionList: [],
  currentThumbnailAction: null,
  currentHighlightedAction: null,
  videoPlaybackRate: 1
}

export const useAnnotationStore = defineStore('annotation', () => {
  const preferenceStore = usePreferenceStore()
  const mainStore = useMainStore()
  let defaultAnnotation = deepClone(DEFAULT_ANNOTATION)
  const state = reactive(DEFAULT_ANNOTATION)
  watch(
    () => [preferenceStore.objects, preferenceStore.regions, preferenceStore.skeletons, preferenceStore.actions],
    (newValue, oldValue) => {
      if (!newValue.includes(true)) {
        utils.notify('You cannot disable all four modes at the same time!', 'warning')
        ;[preferenceStore.objects, preferenceStore.regions, preferenceStore.skeletons, preferenceStore.actions] =
          oldValue
      } else if (!newValue.slice(0, 3).includes(true) && newValue.at(-1) === true) {
        state.mode = 'action'
      } else if (!preferenceStore[state.mode + 's']) {
        state.mode = ['object', 'region', 'skeleton'].find((item) => preferenceStore[item + 's'])
      }
    },
    {
      immediate: true
    }
  )
  watch(
    () => state.keyframeList,
    (newValue) => {
      if (newValue.length >= 2) {
        state.leftCurrentFrame = newValue[0]
        state.rightCurrentFrame = newValue[1]
      } else if (newValue.length === 1) {
        state.rightCurrentFrame = newValue[0]
        state.leftCurrentFrame = newValue[0]
      } else {
        state.rightCurrentFrame = 0
        state.leftCurrentFrame = 0
      }
    }
  )
  watch(
    () => [
      state.leftCurrentFrame,
      state.rightCurrentFrame,
      state.currentHighlightedAction,
      state.currentHighlightedAction?.start,
      state.currentHighlightedAction?.end,
      state.skillAnnotationList.length
    ],
    () => {
      const action = state.currentHighlightedAction
      if (!action) return

      if (!state.skillAnnotationList.includes(action)) {
        state.currentHighlightedAction = null
        if (state.currentThumbnailAction === action) {
          state.currentThumbnailAction = null
        }
        return
      }

      const tolerance = 3
      const minFrame = Math.min(action.start, action.end) - tolerance
      const maxFrame = Math.max(action.start, action.end) + tolerance
      const leftFrame = state.leftCurrentFrame
      const rightFrame = state.rightCurrentFrame

      if (leftFrame < minFrame || leftFrame > maxFrame || rightFrame < minFrame || rightFrame > maxFrame) {
        state.currentHighlightedAction = null
        if (state.currentThumbnailAction === action) {
          state.currentThumbnailAction = null
        }
      }
    }
  )
  watch(
    () => [
      state.objectAnnotationListMap,
      state.regionAnnotationListMap,
      state.skeletonAnnotationListMap,
      state.skillAnnotationList,
      state.keyframeList
    ],
    () => {
      mainStore.isSaved = false
    },
    { deep: true }
  )
  return {
    ...toRefs(state),
    hasVideo: computed(() => {
      return !!(state.video && state.video.src)
    }),
    reset: () => {
      const annotation = deepClone(defaultAnnotation)
      annotation.mode = state.mode
      annotation.zoom = state.zoom
      annotation.skeletonTypeId = state.skeletonTypeId
      annotation.isSaved = true
      Object.keys(state).map((key) => (state[key] = annotation[key]))
    },
    exportAnnotation: () => {
      const objectAnnotationListMap = {}
      for (const frame in state.objectAnnotationListMap) {
        if (state.objectAnnotationListMap[frame].length) {
          objectAnnotationListMap[frame] = state.objectAnnotationListMap[frame]
        }
      }
      const regionAnnotationListMap = {}
      for (const frame in state.regionAnnotationListMap) {
        if (state.regionAnnotationListMap[frame].length) {
          regionAnnotationListMap[frame] = state.regionAnnotationListMap[frame]
        }
      }
      // remove type in each skeletonAnnotation
      const skeletonAnnotationListMap = {}
      for (const frame in state.skeletonAnnotationListMap) {
        if (state.skeletonAnnotationListMap[frame].length) {
          skeletonAnnotationListMap[frame] = state.skeletonAnnotationListMap[frame].map((skeletonAnnotation) => {
            return {
              instance: skeletonAnnotation.instance,
              score: skeletonAnnotation.score,
              centerX: skeletonAnnotation.centerX,
              centerY: skeletonAnnotation.centerY,
              typeId: skeletonAnnotation.typeId,
              color: skeletonAnnotation.color,
              _ratio: skeletonAnnotation._ratio,
              pointList: skeletonAnnotation.pointList
            }
          })
        }
      }
      mainStore.isSaved = true
      return {
        video: state.video,
        // keyframeList: state.keyframeList,
        // objectAnnotationListMap,
        // regionAnnotationListMap,
        // skeletonAnnotationListMap,
        skillAnnotationList: state.skillAnnotationList
      }
    },
    importAnnotation: (data) => {
      const {
        video,
        keyframeList = [],
        objectAnnotationListMap = {},
        regionAnnotationListMap = {},
        skeletonAnnotationListMap = {},
        skillAnnotationList = []
      } = data
      /// video
      if (!state.video.src && video.src.startsWith('blob')) {
        throw 'The src of video is blob (local), please load video first!'
      } else if (!state.video.src && !video.src.startsWith('blob')) {
        state.video = video
        mainStore.videoFormat = video.src.split('.').at(-1).toLowerCase()
      } else {
        if (state.video.duration && video.duration && state.video.duration !== video.duration) {
          throw `The duration of annotation and the video does not match (duration ${state.video.duration} != ${video.duration}).`
        }
        if (state.video.frames && video.frames && state.video.frames !== video.frames) {
          throw `The frames of annotation and the video does not match (duration ${state.video.frames} != ${video.frames}).`
        }
        if (state.video.width && video.width && state.video.width !== video.width) {
          utils.notify(
            `The width of annotation and the video does not match (width ${state.video.width} != ${video.width}).`,
            'warning'
          )
        }
        if (state.video.height && video.height && state.video.height !== video.height) {
          utils.notify(
            `The height of annotation and the video does not match (width ${state.video.height} != ${video.height}).`,
            'warning'
          )
        }
      }
      /// keyframeList
      state.keyframeList = Array.isArray(keyframeList) ? keyframeList : []
      /// objectAnnotationListMap
      for (let frame in objectAnnotationListMap) {
        const objectAnnotationList = objectAnnotationListMap[frame]
        for (let i in objectAnnotationList) {
          let objectAnnotation = objectAnnotationList[i]
          objectAnnotationList[i] = new ObjectAnnotation(
            objectAnnotation.x,
            objectAnnotation.y,
            objectAnnotation.width,
            objectAnnotation.height,
            objectAnnotation.labelId,
            objectAnnotation.color,
            objectAnnotation.instance,
            objectAnnotation.score
          )
        }
      }
      state.objectAnnotationListMap = objectAnnotationListMap
      /// regionAnnotationListMap
      for (let frame in regionAnnotationListMap) {
        const regionAnnotationList = regionAnnotationListMap[frame]
        for (let i in regionAnnotationList) {
          let regionAnnotation = regionAnnotationList[i]
          regionAnnotationList[i] = new RegionAnnotation(
            regionAnnotation.pointList,
            regionAnnotation.labelId,
            regionAnnotation.color,
            regionAnnotation.instance,
            regionAnnotation.score
          )
        }
      }
      state.regionAnnotationListMap = regionAnnotationListMap
      /// skeletonAnnotationListMap
      for (let frame in skeletonAnnotationListMap) {
        const skeletonAnnotationList = skeletonAnnotationListMap[frame]
        for (let i in skeletonAnnotationList) {
          let skeletonAnnotation = skeletonAnnotationList[i]
          const newSkeletonAnnotation = new SkeletonAnnotation(
            skeletonAnnotation.centerX,
            skeletonAnnotation.centerY,
            skeletonAnnotation.typeId,
            skeletonAnnotation.color,
            skeletonAnnotation.instance,
            skeletonAnnotation.score
          )
          newSkeletonAnnotation._ratio = skeletonAnnotation._ratio
          newSkeletonAnnotation.pointList = skeletonAnnotation.pointList
          skeletonAnnotationList[i] = newSkeletonAnnotation
        }
      }
      state.skeletonAnnotationListMap = skeletonAnnotationListMap
      /// skillAnnotationList
      for (let i in skillAnnotationList) {
        const actionAnnotation = skillAnnotationList[i]
        skillAnnotationList[i] = new ActionAnnotation(
          actionAnnotation.start,
          actionAnnotation.end,
          actionAnnotation.action,
          actionAnnotation.move ?? actionAnnotation.outcome,
          actionAnnotation.posture,
          actionAnnotation.object ?? actionAnnotation.person,
          actionAnnotation.color,
          actionAnnotation.description,
          actionAnnotation.is_mistake
        )
      }
      state.skillAnnotationList = skillAnnotationList
      mainStore.isSaved = true
    }
  }
})
