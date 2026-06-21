import { quasar, transformAssetUrls } from '@quasar/vite-plugin'
import vue from '@vitejs/plugin-vue'
import { spawn } from 'child_process'
import fs from 'fs'
import path from 'path'
import { QuasarResolver } from 'unplugin-vue-components/resolvers'
import Components from 'unplugin-vue-components/vite'
import { defineConfig } from 'vite'
import monacoEditorPlugin from 'vite-plugin-monaco-editor'

function llmSelfSupervisedOutputsPlugin() {
  const outputsRoute = '/llm-self-supervised/outputs'
  const videosRoute = '/llm-self-supervised/videos'
  const runRoute = '/llm-self-supervised/run'
  const llmProjectRoot = path.resolve(__dirname, '..', 'llm_self_supervised_annotation')
  const inputDir = path.resolve(__dirname, '..', 'xml_and_videos_for_selfsupervising')
  const publicBboxesDir = path.resolve(__dirname, 'public', 'bboxes')
  const uploadDir = path.join(llmProjectRoot, 'scratch', 'uploads')
  const outputsDir = path.join(llmProjectRoot, 'data', 'outputs')
  let activeRun = false

  const slugFromFilename = (filename) =>
    path
      .basename(filename, path.extname(filename))
      .toLowerCase()
      .replace(/[^a-z0-9]+/g, '_')
      .replace(/^_+|_+$/g, '')

  const readJsonBody = (req) =>
    new Promise((resolve, reject) => {
      let body = ''
      req.setEncoding('utf8')
      req.on('data', (chunk) => {
        body += chunk
        if (body.length > 20000) {
          reject(new Error('Request body is too large'))
          req.destroy()
        }
      })
      req.on('end', () => {
        try {
          resolve(body ? JSON.parse(body) : {})
        } catch (error) {
          reject(error)
        }
      })
      req.on('error', reject)
    })

  const streamRequestToFile = (req, filePath) =>
    new Promise((resolve, reject) => {
      fs.mkdirSync(path.dirname(filePath), { recursive: true })
      const output = fs.createWriteStream(filePath)
      req.pipe(output)
      req.on('error', reject)
      output.on('error', reject)
      output.on('finish', () => resolve(filePath))
    })

  const parseAppBboxPath = (videoFileName) => {
    const stem = path.basename(videoFileName || '', path.extname(videoFileName || ''))
    const match = stem.match(/^(new|old)_(.+?)_videos_(\d+)$/i)
    if (!match) {
      return null
    }

    const [, prefix, coreName, viewNumber] = match
    const tracksPath = path.join(publicBboxesDir, prefix.toLowerCase(), coreName, 'tracks', `${viewNumber}.xml`)
    const flatPath = path.join(publicBboxesDir, prefix.toLowerCase(), coreName, `${viewNumber}.xml`)

    return {
      expected: tracksPath,
      xmlPath: fs.existsSync(tracksPath) ? tracksPath : fs.existsSync(flatPath) ? flatPath : null
    }
  }

  const findLocalVideoPath = (videoFileName) => {
    const requestedName = path.basename(videoFileName || '')
    const requestedSlug = slugFromFilename(requestedName)
    const searchDirs = [inputDir, __dirname, path.join(__dirname, 'public')]

    for (const dir of searchDirs) {
      if (!fs.existsSync(dir)) {
        continue
      }

      const files = fs.readdirSync(dir)
      const videoName = files.find((name) => {
        const ext = path.extname(name).toLowerCase()
        return ['.mp4', '.mov', '.m4v', '.avi', '.mkv'].includes(ext) && slugFromFilename(name) === requestedSlug
      })
      if (videoName) {
        return path.join(dir, videoName)
      }
    }

    return null
  }

  const findXmlPath = (videoFileName) => {
    const requestedName = path.basename(videoFileName || '')
    const requestedSlug = slugFromFilename(requestedName)
    const inputFiles = fs.existsSync(inputDir) ? fs.readdirSync(inputDir) : []
    const xmlName = inputFiles.find(
      (name) => path.extname(name).toLowerCase() === '.xml' && slugFromFilename(name) === requestedSlug
    )

    if (xmlName) {
      return {
        expected: path.join(inputDir, `${requestedSlug}.xml`),
        xmlPath: path.join(inputDir, xmlName)
      }
    }

    const appBbox = parseAppBboxPath(videoFileName)
    if (appBbox) {
      return appBbox
    }

    return {
      expected: path.join(inputDir, `${requestedSlug}.xml`),
      xmlPath: null
    }
  }

  const findInputPair = (videoFileName, uploadedVideoPath = null) => {
    const requestedSlug = slugFromFilename(videoFileName || '')
    const videoPath = uploadedVideoPath || findLocalVideoPath(videoFileName)
    const xmlInfo = findXmlPath(videoFileName)

    if (!videoPath || !xmlInfo.xmlPath) {
      return null
    }

    return {
      videoPath,
      xmlPath: xmlInfo.xmlPath,
      videoName: path.basename(videoPath),
      videoSlug: requestedSlug,
      outputPath: path.join(outputsDir, `${requestedSlug}_annotation.json`)
    }
  }

  const writeEvent = (res, payload) => {
    res.write(`${JSON.stringify(payload)}\n`)
  }

  const writeSplitLines = (res, stream, chunk, bufferRef) => {
    bufferRef.value += chunk.toString()
    const lines = bufferRef.value.split(/\r?\n/)
    bufferRef.value = lines.pop() || ''
    for (const line of lines) {
      if (line.trim()) {
        writeEvent(res, { type: 'log', stream, message: line })
      }
    }
  }

  const serveOutput = (req, res, next) => {
    const requestPath = decodeURIComponent((req.url || '').split('?')[0])
    const fileName = path.basename(requestPath)
    if (!fileName || !fileName.endsWith('.json')) {
      next()
      return
    }

    const filePath = path.join(outputsDir, fileName)
    if (!filePath.startsWith(outputsDir)) {
      res.statusCode = 403
      res.end('Forbidden')
      return
    }

    fs.readFile(filePath, 'utf8', (error, data) => {
      if (error) {
        res.statusCode = error.code === 'ENOENT' ? 404 : 500
        res.end(error.code === 'ENOENT' ? 'Not found' : 'Could not read LLM analysis output')
        return
      }
      res.setHeader('Content-Type', 'application/json; charset=utf-8')
      res.end(data)
    })
  }

  const serveInputVideo = (req, res, next) => {
    const requestPath = decodeURIComponent((req.url || '').split('?')[0])
    const fileName = path.basename(requestPath)
    const ext = path.extname(fileName).toLowerCase()
    if (!fileName || !['.mp4', '.mov', '.m4v', '.avi', '.mkv'].includes(ext)) {
      next()
      return
    }

    const filePath = path.join(inputDir, fileName)
    if (!filePath.startsWith(inputDir)) {
      res.statusCode = 403
      res.end('Forbidden')
      return
    }

    fs.stat(filePath, (error, stat) => {
      if (error) {
        res.statusCode = error.code === 'ENOENT' ? 404 : 500
        res.end(error.code === 'ENOENT' ? 'Not found' : 'Could not read input video')
        return
      }
      res.setHeader('Content-Type', 'video/mp4')
      res.setHeader('Content-Length', stat.size)
      fs.createReadStream(filePath).pipe(res)
    })
  }

  const runPipeline = async (req, res) => {
    if (req.method !== 'POST') {
      res.statusCode = 405
      res.setHeader('Allow', 'POST')
      res.end('Method not allowed')
      return
    }
    if (activeRun) {
      res.statusCode = 409
      res.end('Another LLM self-supervised run is already active')
      return
    }

    const requestUrl = new URL(req.url || '', 'http://localhost')
    const contentType = String(req.headers['content-type'] || '').toLowerCase()
    let body = {}
    let uploadedVideoPath = null
    try {
      if (contentType.includes('application/octet-stream')) {
        const videoFileName = path.basename(requestUrl.searchParams.get('videoFileName') || '')
        if (!videoFileName) {
          throw new Error('Missing videoFileName query parameter for uploaded video.')
        }
        body.videoFileName = videoFileName
        uploadedVideoPath = path.join(uploadDir, videoFileName)
        await streamRequestToFile(req, uploadedVideoPath)
      } else {
        body = await readJsonBody(req)
      }
    } catch (error) {
      res.statusCode = 400
      res.end(`Invalid run request: ${error.message}`)
      return
    }

    const inputPair = findInputPair(body.videoFileName, uploadedVideoPath)
    if (!inputPair) {
      const localVideoPath = uploadedVideoPath || findLocalVideoPath(body.videoFileName)
      const xmlInfo = findXmlPath(body.videoFileName)
      res.statusCode = 404
      res.end(
        [
          `Could not prepare LLM input for loaded video "${body.videoFileName || '(missing)'}".`,
          `video_found=${Boolean(localVideoPath)}${localVideoPath ? ` (${localVideoPath})` : ''}`,
          `xml_found=${Boolean(xmlInfo.xmlPath)}${xmlInfo.xmlPath ? ` (${xmlInfo.xmlPath})` : ''}`,
          `expected_public_bbox_xml=${xmlInfo.expected || '(not inferable)'}`,
          `Known lookup roots: ${inputDir}; ${publicBboxesDir}.`,
          'If the video was selected from your filesystem, reload it through the file picker so the browser can upload it to the local pipeline server.'
        ].join('\n')
      )
      return
    }

    activeRun = true
    res.statusCode = 200
    res.setHeader('Content-Type', 'application/x-ndjson; charset=utf-8')
    res.setHeader('Cache-Control', 'no-store')

    const args = [
      'scripts/run_full_pipeline.py',
      '--video-path',
      inputPair.videoPath,
      '--xml-path',
      inputPair.xmlPath,
      '--video-name',
      inputPair.videoSlug,
      '--skip-discover',
      '--force-sheets',
      '--force-pose',
      '--force-agent'
    ]
    writeEvent(res, {
      type: 'start',
      videoName: inputPair.videoName,
      videoSlug: inputPair.videoSlug,
      message: `Starting LLM self-supervised analysis for ${inputPair.videoName}`
    })
    writeEvent(res, { type: 'log', stream: 'system', message: `python ${args.join(' ')}` })

    const child = spawn('python', args, {
      cwd: llmProjectRoot,
      env: process.env,
      windowsHide: true
    })
    const stdoutBuffer = { value: '' }
    const stderrBuffer = { value: '' }

    child.stdout.on('data', (chunk) => writeSplitLines(res, 'stdout', chunk, stdoutBuffer))
    child.stderr.on('data', (chunk) => writeSplitLines(res, 'stderr', chunk, stderrBuffer))
    child.on('error', (error) => {
      writeEvent(res, { type: 'error', message: error.message })
      activeRun = false
      res.end()
    })
    child.on('close', (code) => {
      if (stdoutBuffer.value.trim()) {
        writeEvent(res, { type: 'log', stream: 'stdout', message: stdoutBuffer.value.trim() })
      }
      if (stderrBuffer.value.trim()) {
        writeEvent(res, { type: 'log', stream: 'stderr', message: stderrBuffer.value.trim() })
      }

      if (code !== 0) {
        writeEvent(res, { type: 'error', code, message: `Pipeline exited with code ${code}.` })
        activeRun = false
        res.end()
        return
      }

      try {
        const annotation = JSON.parse(fs.readFileSync(inputPair.outputPath, 'utf8'))
        writeEvent(res, {
          type: 'done',
          code,
          outputPath: inputPair.outputPath,
          annotation,
          message: `Analysis complete. Imported ${annotation.annotation?.skillAnnotationList?.length || 0} segment(s).`
        })
      } catch (error) {
        writeEvent(res, { type: 'error', code, message: `Could not read output annotation: ${error.message}` })
      }
      activeRun = false
      res.end()
    })
  }

  return {
    name: 'llm-self-supervised-outputs',
    configureServer(server) {
      server.middlewares.use(outputsRoute, serveOutput)
      server.middlewares.use(videosRoute, serveInputVideo)
      server.middlewares.use(runRoute, runPipeline)
    },
    configurePreviewServer(server) {
      server.middlewares.use(outputsRoute, serveOutput)
      server.middlewares.use(videosRoute, serveInputVideo)
      server.middlewares.use(runRoute, runPipeline)
    }
  }
}

export default defineConfig({
  base: '',
  server: {
    host: '0.0.0.0',
    open: true
  },
  publicDir: 'public',
  resolve: {
    alias: {
      '~': path.resolve(__dirname, './src')
    }
  },
  plugins: [
    llmSelfSupervisedOutputsPlugin(),
    vue({
      template: { transformAssetUrls }
    }),
    Components({
      resolvers: [QuasarResolver()]
    }),
    quasar({
      autoImportComponentCase: 'pascal'
    }),
    monacoEditorPlugin({
      languageWorkers: ['editorWorkerService', 'json'],
      publicPath: 'https://unpkg.com/vite-plugin-monaco-editor@1.0.10/cdn'
    })
  ],
  define: {
    PACKAGE_VERSION: JSON.stringify(process.env.npm_package_version)
  }
})
