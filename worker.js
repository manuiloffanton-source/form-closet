import * as ort from './ort.wasm.min.mjs'
ort.env.wasm.numThreads = 1
ort.env.wasm.wasmPaths = new URL('./', import.meta.url).href
const sessions = {}
self.onmessage = async ({ data: { kind, pixels } }) => {
  try {
    const clip = kind === 'clip',
      n = clip ? 224 : 320
    const model = (sessions[kind] ??= await ort.InferenceSession.create(
      new URL(kind + '.onnx', import.meta.url).href,
      { executionProviders: ['wasm'], graphOptimizationLevel: 'basic' },
    ))
    const mean = clip ? [0.48145466, 0.4578275, 0.40821073] : [0.485, 0.456, 0.406]
    const std = clip ? [0.26862954, 0.26130258, 0.27577711] : [0.229, 0.224, 0.225]
    const values = new Float32Array(3 * n * n)
    for (let i = 0; i < n * n; i++)
      for (let c = 0; c < 3; c++) values[c * n * n + i] = (pixels[i * 4 + c] / 255 - mean[c]) / std[c]
    const result = await model.run({
      [model.inputNames[0]]: new ort.Tensor('float32', values, [1, 3, n, n]),
    })
    self.postMessage(result[clip ? 'image_embeds' : model.outputNames[0]].data)
  } catch (err) {
    console.error(err.message)
    self.postMessage(null)
  }
}
