import { MultiPersonPostureManager, formatAgeRange } from './postureAnalyzer.js?v=6';
import { AudioFeedback } from './audio.js?v=6';
import {
  drawVideoFrame,
  drawStillImageFrame,
  drawPostureOverlay,
  drawStandaloneFaceOverlays,
  renderDemoSceneAndLandmarks,
  drawHistoryChart,
} from './renderer.js?v=6';

const SCORE_RING_CIRCUMFERENCE = 2 * Math.PI * 50; // r=50
const DETECT_INTERVAL_MS = 55; // ~18 FPS pose inference while rendering smoothly at 60 FPS
const AGE_DETECT_INTERVAL_MS = 420; // ~2.4 FPS age & gender inference (smooth & lightweight)
const LANDMARK_HOLDOVER_MS = 700;
const FACE_HOLDOVER_MS = 1800;

// Direct CORS-enabled Google Cloud Storage mirrors (bypassing broken tfhub.dev -> kaggle redirects)
const GCS_MOVENET_URLS = {
  multipose:
    'https://storage.googleapis.com/tfhub-tfjs-modules/google/tfjs-model/movenet/multipose/lightning/1/model.json',
  thunder:
    'https://storage.googleapis.com/tfhub-tfjs-modules/google/tfjs-model/movenet/singlepose/thunder/4/model.json',
  lightning:
    'https://storage.googleapis.com/tfhub-tfjs-modules/google/tfjs-model/movenet/singlepose/lightning/4/model.json',
};

const MEDIAPIPE_VERSION = '0.10.18';
const MEDIAPIPE_ESM_URL = `https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@${MEDIAPIPE_VERSION}/vision_bundle.mjs`;
const MEDIAPIPE_WASM_URL = `https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@${MEDIAPIPE_VERSION}/wasm`;
const MEDIAPIPE_MODEL_URL =
  'https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/1/pose_landmarker_full.task';

// Offscreen 2D canvas guarantees real RGB pixels (avoids Safari/Chrome WebGL <video> texture bugs)
const detectCanvas = document.createElement('canvas');
const detectCtx = detectCanvas.getContext('2d', { willReadFrequently: true });

// Map MoveNet 17 keypoints -> 33-landmark layout expected by PostureAnalyzer & renderer
const MOVENET_TO_BLAZEPOSE_INDEX = {
  nose: 0,
  left_eye: 2,
  right_eye: 5,
  left_ear: 7,
  right_ear: 8,
  left_shoulder: 11,
  right_shoulder: 12,
  left_elbow: 13,
  right_elbow: 14,
  left_wrist: 15,
  right_wrist: 16,
  left_hip: 23,
  right_hip: 24,
};

const MOVENET_INDEX_NAMES = [
  'nose',
  'left_eye',
  'right_eye',
  'left_ear',
  'right_ear',
  'left_shoulder',
  'right_shoulder',
  'left_elbow',
  'right_elbow',
  'left_wrist',
  'right_wrist',
  'left_hip',
  'right_hip',
  'left_knee',
  'right_knee',
  'left_ankle',
  'right_ankle',
];

// DOM Elements
const els = {
  cameraCard: document.getElementById('cameraCard'),
  video: document.getElementById('webcam'),
  canvas: document.getElementById('overlayCanvas'),
  shutterFlash: document.getElementById('shutterFlash'),
  statusBadge: document.getElementById('statusBadge'),
  statusText: document.getElementById('statusText'),
  peopleCountPill: document.getElementById('peopleCountPill'),
  peopleCountText: document.getElementById('peopleCountText'),
  cameraSelect: document.getElementById('cameraSelect'),
  fpsPill: document.getElementById('fpsPill'),
  aiToast: document.getElementById('aiToast'),
  aiToastText: document.getElementById('aiToastText'),
  btnToggleAgeGender: document.getElementById('btnToggleAgeGender'),
  btnToggleOverlay: document.getElementById('btnToggleOverlay'),
  btnToggleMirror: document.getElementById('btnToggleMirror'),
  ageGenderFrame: document.getElementById('ageGenderFrame'),
  startOverlay: document.getElementById('startOverlay'),
  loadingOverlay: document.getElementById('loadingOverlay'),
  loadingText: document.getElementById('loadingText'),
  calibrationOverlay: document.getElementById('calibrationOverlay'),
  calibrationCount: document.getElementById('calibrationCount'),
  calibrationMsg: document.getElementById('calibrationMsg'),
  cameraHudBottom: document.getElementById('cameraHudBottom'),
  demoControls: document.getElementById('demoControls'),
  errorBanner: document.getElementById('errorBanner'),
  btnStartCamera: document.getElementById('btnStartCamera'),
  btnUploadPhotoStart: document.getElementById('btnUploadPhotoStart'),
  btnUploadPhotoBar: document.getElementById('btnUploadPhotoBar'),
  photoFileInput: document.getElementById('photoFileInput'),
  btnDemoMode: document.getElementById('btnDemoMode'),
  btnStopCamera: document.getElementById('btnStopCamera'),
  btnTakePhoto: document.getElementById('btnTakePhoto'),
  btnTimedPhoto: document.getElementById('btnTimedPhoto'),
  btnCalibrate: document.getElementById('btnCalibrate'),
  calibrateLabel: document.getElementById('calibrateLabel'),
  btnResetCalibration: document.getElementById('btnResetCalibration'),
  btnResetSession: document.getElementById('btnResetSession'),
  snapshotsCard: document.getElementById('snapshotsCard'),
  snapshotsGrid: document.getElementById('snapshotsGrid'),
  snapshotsCountText: document.getElementById('snapshotsCountText'),
  btnClearSnapshots: document.getElementById('btnClearSnapshots'),
  peopleRosterCard: document.getElementById('peopleRosterCard'),
  peopleRosterList: document.getElementById('peopleRosterList'),
  rosterCountBadge: document.getElementById('rosterCountBadge'),
  personFocusTag: document.getElementById('personFocusTag'),
  demographicsTag: document.getElementById('demographicsTag'),
  personModeButtons: document.querySelectorAll('.seg-btn[data-person-mode]'),
  viewButtons: document.querySelectorAll('.seg-btn[data-view]'),
  demoPoseButtons: document.querySelectorAll('.chip-btn[data-demo-pose]'),
  viewModeBadge: document.getElementById('viewModeBadge'),
  scoreRingProgress: document.getElementById('scoreRingProgress'),
  scoreNumber: document.getElementById('scoreNumber'),
  baselineTag: document.getElementById('baselineTag'),
  coachingHeadline: document.getElementById('coachingHeadline'),
  coachingTip: document.getElementById('coachingTip'),
  toggleSound: document.getElementById('toggleSound'),
  sensitivitySelect: document.getElementById('sensitivitySelect'),
  alertDelayRange: document.getElementById('alertDelayRange'),
  alertDelayValue: document.getElementById('alertDelayValue'),
  statDuration: document.getElementById('statDuration'),
  statGoodPct: document.getElementById('statGoodPct'),
  statStreak: document.getElementById('statStreak'),
  statAlerts: document.getElementById('statAlerts'),
  sessionStatusText: document.getElementById('sessionStatusText'),
  historyChart: document.getElementById('historyChart'),
  chartEmpty: document.getElementById('chartEmpty'),
};

const manager = new MultiPersonPostureManager();
const audio = new AudioFeedback();

const state = {
  mode: 'idle', // 'idle' | 'webcam' | 'demo' | 'photo'
  personMode: 'multi', // 'multi' | 'single'
  demoPose: 'group',
  mirror: true,
  showSkeleton: true,
  showAgeGender: true,
  alertGraceSeconds: 5,
  selectedDeviceId: '',

  // Active AI engine ('movenet' | 'mediapipe')
  engineType: null,
  engineLabel: '',
  detector: null, // MoveNet detector OR MediaPipe PoseLandmarker
  detectorForMode: null, // 'multi' | 'single'
  detectorPromise: null,
  mpRunningMode: 'IMAGE',
  isDetecting: false,
  lastDetectRunMs: 0,
  lastValidPeopleMs: 0,
  lastConfidencePct: 0,
  lastFrameLuma: 100,

  // Age & Gender engine (isolated iframe)
  ageGenderReady: false,
  ageGenderInitStarted: false,
  isDetectingFaces: false,
  lastFaceDetectMs: 0,
  lastValidFacesMs: 0,
  latestFaces: [],
  uploadedFaces: [],

  stream: null,
  rafId: null,
  latestRawPeople: [], // [{ trackId, landmarks, confidence }]
  latestEvaluatedPeople: [], // output of manager.analyzeMany(...)
  selectedPersonKey: null,
  personHitBoxes: [], // [{ key, x, y, w, h }]

  uploadedImage: null,
  uploadedRawPeople: [],

  fps: 0,
  frameCount: 0,
  fpsTimer: 0,

  badPostureStartMs: null,
  lastAlertMs: 0,
  countdownTimerId: null,
  snapshots: [],
  lastRosterRenderMs: 0,

  session: {
    activeSeconds: 0,
    goodSeconds: 0,
    streakSeconds: 0,
    alertsCount: 0,
    history: [],
    lastStatTickMs: 0,
    lastHistorySampleMs: 0,
  },
};

function formatTime(totalSeconds) {
  const s = Math.max(0, Math.floor(totalSeconds));
  const mins = Math.floor(s / 60);
  const secs = s % 60;
  return `${String(mins).padStart(2, '0')}:${String(secs).padStart(2, '0')}`;
}

function showError(message) {
  els.errorBanner.textContent = message;
  els.errorBanner.hidden = false;
}

function hideError() {
  els.errorBanner.hidden = true;
}

function showAiToast(message, isError = false) {
  els.aiToastText.textContent = message;
  els.aiToast.className = isError ? 'ai-toast error' : 'ai-toast';
  els.aiToast.hidden = false;
}

function hideAiToast() {
  els.aiToast.hidden = true;
}

/**
 * Draw video or image onto a clean 2D canvas and sample average luminance to catch black frames.
 */
function captureSourceToDetectCanvas(source, srcW, srcH, maxDim = 480) {
  const scale = Math.min(1, maxDim / Math.max(srcW, srcH));
  const cw = Math.max(160, Math.round(srcW * scale));
  const ch = Math.max(120, Math.round(srcH * scale));

  if (detectCanvas.width !== cw || detectCanvas.height !== ch) {
    detectCanvas.width = cw;
    detectCanvas.height = ch;
  }

  detectCtx.drawImage(source, 0, 0, cw, ch);

  // Sample 16 spread-out pixels to verify the frame is not completely black
  let lumaSum = 0;
  let samples = 0;
  try {
    const imgData = detectCtx.getImageData(0, 0, cw, ch).data;
    const stepX = Math.max(1, Math.floor(cw / 5));
    const stepY = Math.max(1, Math.floor(ch / 4));
    for (let y = Math.floor(stepY / 2); y < ch; y += stepY) {
      for (let x = Math.floor(stepX / 2); x < cw; x += stepX) {
        const idx = (y * cw + x) * 4;
        lumaSum += 0.299 * imgData[idx] + 0.587 * imgData[idx + 1] + 0.114 * imgData[idx + 2];
        samples += 1;
      }
    }
  } catch {
    lumaSum = 100;
    samples = 1;
  }

  return {
    cw,
    ch,
    avgLuma: samples > 0 ? Math.round(lumaSum / samples) : 100,
  };
}

async function waitForTFJS(timeoutMs = 12000) {
  const start = performance.now();
  while (!window.tf || !window.poseDetection) {
    if (performance.now() - start > timeoutMs) {
      throw new Error('TensorFlow.js scripts did not load');
    }
    await new Promise((r) => setTimeout(r, 80));
  }
}

/**
 * Access and initialize the isolated Age & Gender face-api engine inside the hidden iframe.
 */
async function ensureAgeGenderEngine(timeoutMs = 15000) {
  const start = performance.now();
  while (!els.ageGenderFrame?.contentWindow?.AgeGenderEngine) {
    if (performance.now() - start > timeoutMs) {
      throw new Error('Age & Gender engine iframe did not load');
    }
    await new Promise((r) => setTimeout(r, 80));
  }
  const engine = els.ageGenderFrame.contentWindow.AgeGenderEngine;
  await engine.init();
  state.ageGenderReady = true;
  return engine;
}

async function disposeDetector() {
  if (!state.detector) return;
  try {
    if (state.engineType === 'movenet' && typeof state.detector.dispose === 'function') {
      state.detector.dispose();
    } else if (state.engineType === 'mediapipe' && typeof state.detector.close === 'function') {
      state.detector.close();
    }
  } catch {
    // ignore cleanup errors
  }
  state.detector = null;
  state.detectorPromise = null;
  state.detectorForMode = null;
  state.engineType = null;
}

/**
 * Load the best available multi-person or single-person model with automatic CORS-safe fallbacks:
 * 1. MoveNet MultiPose Lightning (up to 6 people) / SinglePose Thunder via CORS-safe GCS mirror
 * 2. MoveNet default URL fallback
 * 3. MediaPipe PoseLandmarker (up to 6 people) fallback
 */
async function ensureDetector(targetPersonMode = state.personMode) {
  if (state.detector && state.detectorForMode === targetPersonMode) {
    return state.detector;
  }

  if (state.detector && state.detectorForMode !== targetPersonMode) {
    await disposeDetector();
  }

  if (!state.detectorPromise) {
    state.detectorPromise = (async () => {
      // Attempt 1: TensorFlow.js MoveNet (best for seated upper-body + multi-person)
      try {
        await waitForTFJS();
        const tf = window.tf;
        const poseDetection = window.poseDetection;

        try {
          await tf.setBackend('webgl');
          await tf.ready();
        } catch {
          await tf.setBackend('cpu');
          await tf.ready();
        }

        const backend = tf.getBackend().toUpperCase();
        const isMulti = targetPersonMode === 'multi';

        const attempts = isMulti
          ? [
              {
                label: `MoveNet Multi (${backend})`,
                config: {
                  modelType: poseDetection.movenet.modelType.MULTIPOSE_LIGHTNING,
                  modelUrl: GCS_MOVENET_URLS.multipose,
                  enableSmoothing: true,
                  enableTracking: true,
                  minPoseScore: 0.16,
                  multiPoseMaxDimension: 256,
                },
              },
              {
                label: `MoveNet Multi (${backend})`,
                config: {
                  modelType: poseDetection.movenet.modelType.MULTIPOSE_LIGHTNING,
                  enableSmoothing: true,
                  enableTracking: true,
                  minPoseScore: 0.16,
                  multiPoseMaxDimension: 256,
                },
              },
            ]
          : [
              {
                label: `MoveNet Thunder (${backend})`,
                config: {
                  modelType: poseDetection.movenet.modelType.SINGLEPOSE_THUNDER,
                  modelUrl: GCS_MOVENET_URLS.thunder,
                  enableSmoothing: true,
                },
              },
              {
                label: `MoveNet Lightning (${backend})`,
                config: {
                  modelType: poseDetection.movenet.modelType.SINGLEPOSE_LIGHTNING,
                  modelUrl: GCS_MOVENET_URLS.lightning,
                  enableSmoothing: true,
                },
              },
            ];

        for (const attempt of attempts) {
          try {
            const det = await poseDetection.createDetector(
              poseDetection.SupportedModels.MoveNet,
              attempt.config
            );
            state.engineType = 'movenet';
            state.engineLabel = attempt.label;
            state.detectorForMode = targetPersonMode;
            return det;
          } catch (moveErr) {
            console.warn(`MoveNet load attempt failed (${attempt.label}):`, moveErr);
          }
        }
      } catch (tfErr) {
        console.warn('TensorFlow.js unavailable, trying MediaPipe fallback:', tfErr);
      }

      // Attempt 2: MediaPipe PoseLandmarker (supports up to 6 people simultaneously via GCS)
      const visionModule = await import(MEDIAPIPE_ESM_URL);
      const { FilesetResolver, PoseLandmarker } = visionModule;
      const wasmFileset = await FilesetResolver.forVisionTasks(MEDIAPIPE_WASM_URL);
      const numPoses = targetPersonMode === 'multi' ? 6 : 1;

      const landmarker = await PoseLandmarker.createFromOptions(wasmFileset, {
        baseOptions: { modelAssetPath: MEDIAPIPE_MODEL_URL, delegate: 'CPU' },
        runningMode: 'IMAGE',
        numPoses,
        minPoseDetectionConfidence: 0.22,
        minPosePresenceConfidence: 0.22,
        minTrackingConfidence: 0.22,
      });

      state.engineType = 'mediapipe';
      state.engineLabel = targetPersonMode === 'multi' ? 'MediaPipe Multi (CPU)' : 'MediaPipe Full (CPU)';
      state.mpRunningMode = 'IMAGE';
      state.detectorForMode = targetPersonMode;
      return landmarker;
    })();
  }

  try {
    state.detector = await state.detectorPromise;
    return state.detector;
  } catch (err) {
    state.detectorPromise = null;
    throw err;
  }
}

/**
 * Convert a single MoveNet 17-keypoint pose to our normalized 33-landmark array.
 */
function movenetPoseToPerson(pose, srcW, srcH) {
  if (!pose || !pose.keypoints || !pose.keypoints.length || !srcW || !srcH) {
    return null;
  }

  const upperScores = [];
  const landmarks = Array.from({ length: 33 }, () => ({
    x: 0.5,
    y: 0.5,
    z: 0,
    visibility: 0,
  }));

  pose.keypoints.forEach((kp, idx) => {
    const name = kp.name || MOVENET_INDEX_NAMES[idx];
    const targetIdx = MOVENET_TO_BLAZEPOSE_INDEX[name];
    const score = kp.score !== undefined ? kp.score : 0.7;

    if (idx <= 6) upperScores.push(score);

    if (targetIdx !== undefined) {
      landmarks[targetIdx] = {
        x: kp.x / srcW,
        y: kp.y / srcH,
        z: 0,
        visibility: score,
      };
    }
  });

  upperScores.sort((a, b) => b - a);
  const top3Avg =
    upperScores.slice(0, 3).reduce((sum, v) => sum + v, 0) / Math.max(1, Math.min(3, upperScores.length));
  const poseScore = pose.score !== undefined ? pose.score : top3Avg;
  const effectiveScore = Math.max(top3Avg, poseScore);

  if (effectiveScore < 0.16) {
    return null;
  }

  // Gentle shoulder fallback if person is extremely close and shoulders are cropped out
  const ls = landmarks[11];
  const rs = landmarks[12];
  const nose = landmarks[0];
  const lEye = landmarks[2];
  const rEye = landmarks[5];

  if (
    (ls.visibility < 0.15 || rs.visibility < 0.15) &&
    nose.visibility >= 0.25 &&
    lEye.visibility >= 0.2 &&
    rEye.visibility >= 0.2
  ) {
    const eyeDist = Math.hypot(lEye.x - rEye.x, lEye.y - rEye.y);
    const estHalfShoulder = Math.max(0.11, eyeDist * 2.0);
    const faceMidX = (lEye.x + rEye.x) / 2;
    const estShoulderY = Math.min(0.98, nose.y + Math.max(0.16, eyeDist * 2.3));

    if (ls.visibility < 0.15) {
      landmarks[11] = { x: faceMidX + estHalfShoulder, y: estShoulderY, z: 0, visibility: 0.2 };
    }
    if (rs.visibility < 0.15) {
      landmarks[12] = { x: faceMidX - estHalfShoulder, y: estShoulderY, z: 0, visibility: 0.2 };
    }
  }

  return {
    trackId: pose.id !== undefined ? pose.id : null,
    landmarks,
    confidence: Math.round(effectiveScore * 100),
  };
}

/**
 * Run pose detection on detectCanvas using whichever engine is active (MoveNet or MediaPipe).
 * Returns [{ trackId, landmarks, confidence }].
 */
async function detectPeopleOnCanvas(cw, ch) {
  if (!state.detector) return [];

  if (state.engineType === 'movenet') {
    const poses = await state.detector.estimatePoses(detectCanvas, { flipHorizontal: false });
    if (!Array.isArray(poses) || !poses.length) return [];

    const people = [];
    for (const pose of poses) {
      const person = movenetPoseToPerson(pose, cw, ch);
      if (person) people.push(person);
    }
    return people;
  }

  if (state.engineType === 'mediapipe') {
    const result = state.detector.detect(detectCanvas);
    const allPoses = result?.poseLandmarks || [];
    return allPoses
      .filter((lm) => lm && lm.length >= 25)
      .map((lm, idx) => ({
        trackId: null,
        landmarks: lm.map((p) => ({
          x: p.x,
          y: p.y,
          z: p.z ?? 0,
          visibility: p.visibility !== undefined ? p.visibility : 1.0,
        })),
        confidence: 85,
        _idx: idx,
      }));
  }

  return [];
}

async function populateCameraDevices(activeDeviceId = '') {
  if (!navigator.mediaDevices?.enumerateDevices) return;
  try {
    const devices = await navigator.mediaDevices.enumerateDevices();
    const cameras = devices.filter((d) => d.kind === 'videoinput');
    if (cameras.length <= 1) {
      els.cameraSelect.hidden = true;
      return;
    }

    els.cameraSelect.innerHTML = '';
    cameras.forEach((cam, idx) => {
      const opt = document.createElement('option');
      opt.value = cam.deviceId;
      opt.textContent = cam.label || `Camera ${idx + 1}`;
      if (cam.deviceId === activeDeviceId) opt.selected = true;
      els.cameraSelect.appendChild(opt);
    });
    els.cameraSelect.hidden = false;
  } catch {
    els.cameraSelect.hidden = true;
  }
}

async function acquireCameraStream(deviceId = '') {
  const preferredConstraints = deviceId
    ? { video: { deviceId: { exact: deviceId }, width: { ideal: 1280 }, height: { ideal: 720 } }, audio: false }
    : { video: { width: { ideal: 1280 }, height: { ideal: 720 }, facingMode: 'user' }, audio: false };

  try {
    return await navigator.mediaDevices.getUserMedia(preferredConstraints);
  } catch (err) {
    if (err.name === 'OverconstrainedError' || err.name === 'ConstraintNotSatisfiedError') {
      return await navigator.mediaDevices.getUserMedia({ video: true, audio: false });
    }
    throw err;
  }
}

async function startWebcamMode(deviceId = state.selectedDeviceId) {
  hideError();
  audio.ensureContext();
  stopMonitoring(false);

  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
    els.startOverlay.hidden = false;
    showError(
      'Webcam access is unavailable in this browser context. Open http://localhost:8080 in Chrome/Safari/Edge, or use "Check a Photo" / "Interactive Demo".'
    );
    return;
  }

  els.startOverlay.hidden = true;
  els.loadingOverlay.hidden = false;
  els.loadingText.textContent = 'Requesting camera permission...';

  try {
    const stream = await acquireCameraStream(deviceId);
    state.stream = stream;
    els.video.srcObject = stream;

    await new Promise((resolve, reject) => {
      const onLoaded = () => {
        cleanup();
        resolve();
      };
      const onErr = (e) => {
        cleanup();
        reject(e);
      };
      const cleanup = () => {
        els.video.removeEventListener('loadedmetadata', onLoaded);
        els.video.removeEventListener('error', onErr);
      };
      if (els.video.readyState >= 1 && els.video.videoWidth > 0) {
        resolve();
      } else {
        els.video.addEventListener('loadedmetadata', onLoaded);
        els.video.addEventListener('error', onErr);
      }
    });

    await els.video.play();
    els.video.width = els.video.videoWidth;
    els.video.height = els.video.videoHeight;

    const activeTrack = stream.getVideoTracks()[0];
    const activeId = activeTrack?.getSettings?.().deviceId || deviceId;
    state.selectedDeviceId = activeId;
    populateCameraDevices(activeId);

    manager.resetTracks();
    state.mode = 'webcam';
    state.latestRawPeople = [];
    state.latestEvaluatedPeople = [];
    state.selectedPersonKey = null;
    state.badPostureStartMs = null;
    state.lastValidPeopleMs = 0;
    state.lastDetectRunMs = 0;
    state.isDetecting = false;
    state.session.lastStatTickMs = performance.now();

    els.loadingOverlay.hidden = true;
    els.cameraHudBottom.hidden = false;
    els.demoControls.hidden = true;
    els.fpsPill.hidden = false;
    els.peopleCountPill.hidden = false;
    els.btnTakePhoto.hidden = false;
    els.btnTimedPhoto.hidden = false;
    els.btnCalibrate.hidden = false;
    els.sessionStatusText.textContent =
      state.personMode === 'multi' ? 'Monitoring multiple people live' : 'Monitoring single person (HD)';

    updateCalibrationBadge();
    startRenderLoop();

    if (!state.detector || state.detectorForMode !== state.personMode) {
      const label = state.personMode === 'multi' ? 'MoveNet Multi-Person AI' : 'MoveNet Thunder HD AI';
      setStatusBadge('neutral', `Loading ${label}...`);
      els.coachingHeadline.textContent = `Loading ${label}`;
      els.coachingTip.textContent = 'Downloading on-device pose model from Google Cloud Storage...';
      showAiToast(`Loading ${label}...`);
    }

    ensureDetector(state.personMode)
      .then(() => {
        hideAiToast();
      })
      .catch((aiErr) => {
        console.error('Pose AI failed to load:', aiErr);
        setStatusBadge('bad', 'AI Load Failed');
        els.coachingHeadline.textContent = 'Could not load Pose AI';
        els.coachingTip.textContent = 'Check your internet connection (needed once to fetch the AI model) and refresh.';
        showAiToast(`AI error: ${aiErr.message || aiErr}`, true);
      });

    // Warm up Age & Gender AI in background (isolated iframe, never blocks webcam/pose)
    if (state.showAgeGender && !state.ageGenderReady && !state.ageGenderInitStarted) {
      state.ageGenderInitStarted = true;
      ensureAgeGenderEngine().catch((err) => {
        console.warn('Age & Gender AI failed to initialize:', err);
        state.ageGenderInitStarted = false;
      });
    }
  } catch (err) {
    console.error('Failed to start camera:', err);
    stopMonitoring(true);
    els.loadingOverlay.hidden = true;

    if (err.name === 'NotAllowedError' || err.name === 'PermissionDeniedError') {
      showError(
        'Camera permission was denied. Allow camera access in your browser (or open http://localhost:8080 in Chrome/Safari).'
      );
    } else if (err.name === 'NotFoundError' || err.name === 'DevicesNotFoundError') {
      showError('No webcam was detected. You can use "Check a Photo" or "Interactive Demo" instead.');
    } else if (err.name === 'NotReadableError') {
      showError('Your webcam is currently in use by another app. Close other video apps and try again.');
    } else {
      showError(`Could not open camera: ${err.message || err}`);
    }
  }
}

function startDemoMode() {
  hideError();
  hideAiToast();
  audio.ensureContext();
  stopMonitoring(false);

  manager.resetTracks();
  state.mode = 'demo';
  state.selectedPersonKey = null;
  state.badPostureStartMs = null;
  state.session.lastStatTickMs = performance.now();

  els.startOverlay.hidden = true;
  els.loadingOverlay.hidden = true;
  els.cameraHudBottom.hidden = false;
  els.demoControls.hidden = false;
  els.fpsPill.hidden = false;
  els.peopleCountPill.hidden = false;
  els.cameraSelect.hidden = true;
  els.btnTakePhoto.hidden = false;
  els.btnTimedPhoto.hidden = false;
  els.btnCalibrate.hidden = false;
  els.sessionStatusText.textContent = 'Running interactive multi-person simulation';

  updateCalibrationBadge();
  startRenderLoop();
}

/**
 * Analyze a user-uploaded still photo (solo or group photo).
 */
async function analyzeUploadedPhoto(file) {
  if (!file) return;
  hideError();
  hideAiToast();
  stopMonitoring(false);

  els.startOverlay.hidden = true;
  els.loadingOverlay.hidden = false;
  els.loadingText.textContent = 'Loading Pose AI & detecting people in photo...';

  try {
    const imgUrl = URL.createObjectURL(file);
    const img = await new Promise((resolve, reject) => {
      const image = new Image();
      image.onload = () => resolve(image);
      image.onerror = () => reject(new Error('Could not decode image file.'));
      image.src = imgUrl;
    });

    await ensureDetector(state.personMode);

    const iw = img.naturalWidth || img.width;
    const ih = img.naturalHeight || img.height;
    const { cw, ch } = captureSourceToDetectCanvas(img, iw, ih, 640);

    const [people, faces] = await Promise.all([
      detectPeopleOnCanvas(cw, ch),
      state.showAgeGender
        ? ensureAgeGenderEngine()
            .then((eng) => eng.detectFromCanvas(detectCanvas, { maxDim: 640, inputSize: 416, scoreThreshold: 0.25 }))
            .catch((err) => {
              console.warn('Photo age/gender detection skipped:', err);
              return [];
            })
        : Promise.resolve([]),
    ]);

    manager.resetTracks();
    state.mode = 'photo';
    state.uploadedImage = img;
    state.uploadedRawPeople = people;
    state.uploadedFaces = faces;
    state.selectedPersonKey = null;

    els.loadingOverlay.hidden = true;
    els.cameraHudBottom.hidden = false;
    els.demoControls.hidden = true;
    els.fpsPill.hidden = true;
    els.peopleCountPill.hidden = false;
    els.cameraSelect.hidden = true;
    els.btnTakePhoto.hidden = false;
    els.btnTimedPhoto.hidden = true;
    els.btnCalibrate.hidden = true;
    els.btnResetCalibration.hidden = true;
    els.sessionStatusText.textContent = `Analyzed photo: ${file.name}`;

    renderUploadedPhoto();
    URL.revokeObjectURL(imgUrl);
  } catch (err) {
    console.error('Photo analysis failed:', err);
    stopMonitoring(true);
    els.loadingOverlay.hidden = true;
    showError(`Could not analyze photo: ${err.message || err}`);
  }
}

function renderUploadedPhoto() {
  if (state.mode !== 'photo' || !state.uploadedImage) return;

  const { width, height, dpr } = syncCanvasSize();
  const ctx = els.canvas.getContext('2d');
  ctx.save();
  ctx.scale(dpr, dpr);

  const transform = drawStillImageFrame(ctx, state.uploadedImage, width, height);
  const iw = state.uploadedImage.naturalWidth || width;
  const ih = state.uploadedImage.naturalHeight || height;

  const evaluated = manager.analyzeMany(state.uploadedRawPeople, iw, ih, false, performance.now());
  if (state.showAgeGender && state.uploadedFaces.length) {
    manager.applyFaceDetections(state.uploadedFaces, evaluated, performance.now());
  }
  state.latestEvaluatedPeople = evaluated;

  ensureValidSelectedPerson(evaluated);
  drawAllPeopleOverlays(ctx, evaluated, width, height, false, transform);

  if (state.showAgeGender && evaluated.length === 0 && state.uploadedFaces.length > 0) {
    drawStandaloneFaceOverlays(ctx, state.uploadedFaces, width, height, false, transform, formatAgeRange);
  }

  ctx.restore();
  updateMultiPersonUI(evaluated, performance.now(), false);
}

function ensureValidSelectedPerson(evaluated) {
  if (!evaluated.length) {
    state.selectedPersonKey = null;
    return null;
  }
  const existing = evaluated.find((p) => p.key === state.selectedPersonKey);
  if (existing) return existing;
  state.selectedPersonKey = evaluated[0].key;
  return evaluated[0];
}

function drawAllPeopleOverlays(ctx, evaluated, width, height, mirror, transform) {
  const hitBoxes = [];
  const showTag = evaluated.length > 1 || state.personMode === 'multi';

  for (const person of evaluated) {
    const isSelected = person.key === state.selectedPersonKey;
    const box = drawPostureOverlay(ctx, person.landmarks, person.analysis, width, height, {
      mirror,
      transform,
      showSkeleton: state.showSkeleton,
      showDemographics: state.showAgeGender,
      demographics: person.demographics,
      personTag: showTag ? person.shortLabel : null,
      accentColor: person.accent,
      isSelected,
    });
    if (box) {
      hitBoxes.push({ key: person.key, ...box });
    }
  }
  state.personHitBoxes = hitBoxes;
}

/**
 * Capture a snapshot photo of the current canvas with all detected people's scores stamped.
 */
function capturePosturePhoto() {
  if (state.mode === 'idle') return;

  audio.playShutterSound();
  els.shutterFlash.classList.add('flash');
  setTimeout(() => els.shutterFlash.classList.remove('flash'), 90);

  const snapCanvas = document.createElement('canvas');
  snapCanvas.width = els.canvas.width;
  snapCanvas.height = els.canvas.height;
  const sctx = snapCanvas.getContext('2d');
  sctx.drawImage(els.canvas, 0, 0);

  const people = state.latestEvaluatedPeople;
  const stampScale = Math.max(1, snapCanvas.width / 800);

  let titleText = 'Posture Check Snapshot';
  let subText = `No person detected • ${new Date().toLocaleTimeString()}`;
  let accentColor = '#38bdf8';
  let badgeScore = null;
  let badgeStatus = 'neutral';

  if (people.length === 1) {
    const p = people[0];
    const demoStr =
      state.showAgeGender && p.demographics?.ageRange
        ? ` • ${p.demographics.genderLabel} ${p.demographics.ageRange}`
        : '';
    titleText = `Posture Score: ${p.analysis.score}/100${demoStr}`;
    subText = `${p.analysis.headline} • ${new Date().toLocaleTimeString()}`;
    badgeScore = p.analysis.score;
    badgeStatus = p.analysis.status;
    accentColor = badgeStatus === 'good' ? '#10b981' : badgeStatus === 'warn' ? '#f59e0b' : '#f43f5e';
  } else if (people.length > 1) {
    const avg = Math.round(people.reduce((s, p) => s + p.analysis.score, 0) / people.length);
    const badCount = people.filter((p) => p.analysis.status === 'bad').length;
    titleText = `${people.length} People • Avg ${avg}/100`;
    subText = people
      .map((p) => {
        const d = state.showAgeGender && p.demographics?.genderLabel ? ` (${p.demographics.genderLabel[0]} ${p.demographics.ageRange})` : '';
        return `${p.shortLabel}:${p.analysis.score}${d}`;
      })
      .join('  ');
    badgeScore = avg;
    badgeStatus = badCount > 0 ? 'bad' : avg >= 82 ? 'good' : 'warn';
    accentColor = badgeStatus === 'good' ? '#10b981' : badgeStatus === 'warn' ? '#f59e0b' : '#f43f5e';
  }

  sctx.save();
  sctx.scale(stampScale, stampScale);
  sctx.fillStyle = 'rgba(11, 15, 23, 0.84)';
  sctx.beginPath();
  sctx.roundRect(16, 16, 360, 56, 10);
  sctx.fill();

  sctx.fillStyle = accentColor;
  sctx.font = '700 15px Inter, system-ui, sans-serif';
  sctx.fillText(titleText, 28, 39);

  sctx.fillStyle = '#e2e8f0';
  sctx.font = '500 12px Inter, system-ui, sans-serif';
  sctx.fillText(subText, 28, 59);
  sctx.restore();

  const dataUrl = snapCanvas.toDataURL('image/png');
  const snapshot = {
    id: Date.now(),
    dataUrl,
    score: badgeScore,
    peopleCount: people.length,
    status: badgeStatus,
    time: new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit', second: '2-digit' }),
  };

  state.snapshots.unshift(snapshot);
  if (state.snapshots.length > 8) state.snapshots.pop();
  renderSnapshotsGrid();
}

function renderSnapshotsGrid() {
  if (!state.snapshots.length) {
    els.snapshotsCard.hidden = true;
    return;
  }

  els.snapshotsCard.hidden = false;
  els.snapshotsCountText.textContent = `${state.snapshots.length} photo${state.snapshots.length === 1 ? '' : 's'} saved — click Download to keep`;

  els.snapshotsGrid.innerHTML = '';
  state.snapshots.forEach((snap) => {
    const card = document.createElement('div');
    card.className = 'snapshot-item';

    const img = document.createElement('img');
    img.src = snap.dataUrl;
    img.alt = `Posture snapshot taken at ${snap.time}`;
    img.className = 'snapshot-thumb';

    const meta = document.createElement('div');
    meta.className = 'snapshot-meta';

    const badge = document.createElement('span');
    badge.className = `snapshot-badge ${snap.status}`;
    badge.textContent =
      snap.score !== null
        ? snap.peopleCount > 1
          ? `${snap.peopleCount}p · ${snap.score}`
          : `${snap.score}/100`
        : snap.time;

    const dl = document.createElement('a');
    dl.href = snap.dataUrl;
    dl.download = `posture-check-${snap.id}.png`;
    dl.className = 'snapshot-download';
    dl.textContent = 'Download';

    meta.appendChild(badge);
    meta.appendChild(dl);
    card.appendChild(img);
    card.appendChild(meta);
    els.snapshotsGrid.appendChild(card);
  });
}

function startTimedPhotoFlow() {
  if ((state.mode !== 'webcam' && state.mode !== 'demo') || state.countdownTimerId) return;
  audio.ensureContext();

  let remaining = 3;
  els.calibrationOverlay.hidden = false;
  els.calibrationCount.textContent = String(remaining);
  els.calibrationMsg.textContent = 'Hold your natural posture — taking photo...';
  audio.playCountdownTick(false);

  state.countdownTimerId = setInterval(() => {
    remaining -= 1;
    if (remaining > 0) {
      els.calibrationCount.textContent = String(remaining);
      audio.playCountdownTick(false);
    } else {
      clearInterval(state.countdownTimerId);
      state.countdownTimerId = null;
      els.calibrationOverlay.hidden = true;
      capturePosturePhoto();
    }
  }, 900);
}

function stopMonitoring(showStart = true) {
  if (state.rafId) {
    cancelAnimationFrame(state.rafId);
    state.rafId = null;
  }
  if (state.countdownTimerId) {
    clearInterval(state.countdownTimerId);
    state.countdownTimerId = null;
    els.calibrationOverlay.hidden = true;
    manager.isCalibrating = false;
  }
  if (state.stream) {
    state.stream.getTracks().forEach((t) => t.stop());
    state.stream = null;
  }
  els.video.srcObject = null;
  state.mode = 'idle';
  state.badPostureStartMs = null;
  state.latestRawPeople = [];
  state.latestEvaluatedPeople = [];
  state.selectedPersonKey = null;
  state.personHitBoxes = [];
  state.uploadedImage = null;
  state.uploadedRawPeople = [];
  state.uploadedFaces = [];
  state.latestFaces = [];
  state.isDetecting = false;
  state.isDetectingFaces = false;
  hideAiToast();

  const ctx = els.canvas.getContext('2d');
  ctx.clearRect(0, 0, els.canvas.width, els.canvas.height);

  if (showStart) {
    els.startOverlay.hidden = false;
    els.cameraHudBottom.hidden = true;
    els.demoControls.hidden = true;
    els.fpsPill.hidden = true;
    els.peopleCountPill.hidden = true;
    els.peopleRosterCard.hidden = true;
    els.personFocusTag.hidden = true;
    els.demographicsTag.hidden = true;
    els.cameraSelect.hidden = true;
    els.cameraCard.className = 'camera-card';
    setStatusBadge('neutral', 'Camera Off');
    els.sessionStatusText.textContent = 'Monitoring paused';
  }
}

function syncCanvasSize() {
  const rect = els.cameraCard.getBoundingClientRect();
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const w = Math.max(320, Math.floor(rect.width));
  const h = Math.max(240, Math.floor(rect.height));

  if (els.canvas.width !== w * dpr || els.canvas.height !== h * dpr) {
    els.canvas.width = w * dpr;
    els.canvas.height = h * dpr;
  }
  return { width: w, height: h, dpr };
}

/**
 * Trigger non-blocking async pose detection on a clean 2D canvas capture of the webcam frame.
 */
function triggerWebcamPoseDetection(now) {
  if (!state.detector || state.isDetecting) return;
  if (now - state.lastDetectRunMs < DETECT_INTERVAL_MS) return;

  const vw = els.video.videoWidth;
  const vh = els.video.videoHeight;
  if (!vw || !vh || els.video.readyState < 2) return;

  state.isDetecting = true;
  state.lastDetectRunMs = now;

  const { cw, ch, avgLuma } = captureSourceToDetectCanvas(els.video, vw, vh, 480);
  state.lastFrameLuma = avgLuma;

  // Trigger lightweight Age & Gender face pass every ~420ms in the isolated iframe
  if (
    state.showAgeGender &&
    state.ageGenderReady &&
    !state.isDetectingFaces &&
    now - state.lastFaceDetectMs >= AGE_DETECT_INTERVAL_MS
  ) {
    const engine = els.ageGenderFrame?.contentWindow?.AgeGenderEngine;
    if (engine) {
      state.isDetectingFaces = true;
      state.lastFaceDetectMs = now;
      engine
        .detectFromCanvas(detectCanvas, { maxDim: 416, inputSize: 320, scoreThreshold: 0.28 })
        .then((faces) => {
          if (state.mode !== 'webcam') return;
          if (faces.length > 0) {
            state.latestFaces = faces;
            state.lastValidFacesMs = performance.now();
            manager.applyFaceDetections(faces, state.latestEvaluatedPeople, performance.now());
          } else if (performance.now() - state.lastValidFacesMs > FACE_HOLDOVER_MS) {
            state.latestFaces = [];
          }
        })
        .catch((err) => {
          console.warn('Age/Gender frame skipped:', err);
        })
        .finally(() => {
          state.isDetectingFaces = false;
        });
    }
  }

  detectPeopleOnCanvas(cw, ch)
    .then((people) => {
      if (state.mode !== 'webcam') return;

      if (people.length > 0) {
        state.latestRawPeople = people;
        state.lastConfidencePct = Math.max(...people.map((p) => p.confidence || 0));
        state.lastValidPeopleMs = performance.now();
      } else {
        state.lastConfidencePct = 0;
        if (performance.now() - state.lastValidPeopleMs > LANDMARK_HOLDOVER_MS) {
          state.latestRawPeople = [];
        }
      }
    })
    .catch(async (err) => {
      console.warn('Pose inference error:', err);
      if (state.engineType === 'movenet' && window.tf && window.tf.getBackend() !== 'cpu') {
        try {
          await window.tf.setBackend('cpu');
          await window.tf.ready();
          state.engineLabel = state.engineLabel.replace('WEBGL', 'CPU');
          return;
        } catch {
          // fall through
        }
      }
      showAiToast(`Detection error: ${err.message || err}`, true);
    })
    .finally(() => {
      state.isDetecting = false;
    });
}

function startRenderLoop() {
  if (state.rafId) cancelAnimationFrame(state.rafId);
  state.fpsTimer = performance.now();
  state.frameCount = 0;

  const loop = (now) => {
    if (state.mode !== 'webcam' && state.mode !== 'demo') return;

    const { width, height, dpr } = syncCanvasSize();
    const ctx = els.canvas.getContext('2d');
    ctx.save();
    ctx.scale(dpr, dpr);

    state.frameCount += 1;
    if (now - state.fpsTimer >= 600) {
      state.fps = Math.round((state.frameCount * 1000) / (now - state.fpsTimer));
      els.fpsPill.textContent =
        state.mode === 'webcam' && state.detector
          ? `${state.fps} FPS • ${state.engineLabel}`
          : `${state.fps} FPS`;
      state.frameCount = 0;
      state.fpsTimer = now;
    }

    let evaluated = null;

    if (state.mode === 'webcam') {
      if (els.video.readyState >= 2 && els.video.videoWidth > 0) {
        const transform = drawVideoFrame(ctx, els.video, width, height, state.mirror);

        if (state.detector) {
          triggerWebcamPoseDetection(now);
          evaluated = manager.analyzeMany(
            state.latestRawPeople,
            els.video.videoWidth,
            els.video.videoHeight,
            state.mirror,
            now
          );
          state.latestEvaluatedPeople = evaluated;
          ensureValidSelectedPerson(evaluated);
          drawAllPeopleOverlays(ctx, evaluated, width, height, state.mirror, transform);

          if (state.showAgeGender && evaluated.length === 0 && state.latestFaces.length > 0) {
            drawStandaloneFaceOverlays(ctx, state.latestFaces, width, height, state.mirror, transform, formatAgeRange);
          }
        }
      }
    } else if (state.mode === 'demo') {
      const demoPeople = renderDemoSceneAndLandmarks(
        ctx,
        width,
        height,
        manager.viewMode,
        state.demoPose,
        now / 1000
      );
      evaluated = manager.analyzeMany(demoPeople, width, height, false, now);
      state.latestEvaluatedPeople = evaluated;
      ensureValidSelectedPerson(evaluated);
      drawAllPeopleOverlays(ctx, evaluated, width, height, false, {
        offsetX: 0,
        offsetY: 0,
        drawW: width,
        drawH: height,
      });
    }

    ctx.restore();

    if (evaluated !== null) {
      updateMultiPersonUI(evaluated, now, true);
    }

    state.rafId = requestAnimationFrame(loop);
  };

  state.rafId = requestAnimationFrame(loop);
}

function setStatusBadge(variant, text) {
  els.statusBadge.className = `status-badge ${variant}`;
  els.statusText.textContent = text;
}

function renderPeopleRoster(evaluated) {
  if (!evaluated.length) {
    els.peopleRosterCard.hidden = true;
    return;
  }

  // Show roster whenever in multi-person mode or more than 1 person is present
  const shouldShow = evaluated.length > 1 || state.personMode === 'multi';
  els.peopleRosterCard.hidden = !shouldShow;
  if (!shouldShow) return;

  els.rosterCountBadge.textContent = `${evaluated.length} ${evaluated.length === 1 ? 'person' : 'people'}`;
  els.peopleRosterList.innerHTML = '';

  evaluated.forEach((p) => {
    const btn = document.createElement('button');
    btn.type = 'button';
    btn.className = `person-chip${p.key === state.selectedPersonKey ? ' selected' : ''}`;
    btn.addEventListener('click', () => {
      state.selectedPersonKey = p.key;
      if (state.mode === 'photo') {
        renderUploadedPhoto();
      } else {
        renderPeopleRoster(state.latestEvaluatedPeople);
      }
    });

    const top = document.createElement('div');
    top.className = 'person-chip-top';

    const label = document.createElement('span');
    label.className = 'person-chip-label';

    const dot = document.createElement('span');
    dot.className = 'person-color-dot';
    dot.style.background = p.accent;

    const labelText = document.createTextNode(p.label);
    label.appendChild(dot);
    label.appendChild(labelText);

    const score = document.createElement('span');
    score.className = `person-chip-score ${p.analysis.status}`;
    score.textContent = `${p.analysis.score}`;

    top.appendChild(label);
    top.appendChild(score);

    const status = document.createElement('span');
    status.className = 'person-chip-status';
    status.textContent = p.analysis.headline;

    btn.appendChild(top);
    if (state.showAgeGender && p.demographics?.ageRange && p.demographics?.genderLabel) {
      const demo = document.createElement('span');
      demo.className = `person-chip-demo ${p.demographics.gender}`;
      demo.textContent = `${p.demographics.genderLabel} · ${p.demographics.ageRange}`;
      btn.appendChild(demo);
    }
    btn.appendChild(status);
    els.peopleRosterList.appendChild(btn);
  });
}

function updateMultiPersonUI(evaluated, now, trackSession = true) {
  const count = evaluated.length;
  els.peopleCountText.textContent = count === 1 ? '1 person' : `${count} people`;

  // Throttle roster DOM rebuild to ~5x/sec so buttons stay effortlessly clickable
  if (now - state.lastRosterRenderMs >= 200 || !trackSession) {
    state.lastRosterRenderMs = now;
    renderPeopleRoster(evaluated);
  }

  if (count === 0) {
    els.cameraCard.className = 'camera-card';
    const isDark = state.mode === 'webcam' && state.lastFrameLuma < 4;
    const activeFaces = state.mode === 'photo' ? state.uploadedFaces : state.latestFaces;
    const headline = isDark ? 'Camera frame is dark' : 'No person detected';
    const tip = isDark
      ? 'Your camera feed looks completely black — check your lens cover, lighting, or try selecting a different camera above.'
      : 'Step into the frame with good lighting so your head and shoulders are visible.';

    setStatusBadge('neutral', headline);
    els.personFocusTag.hidden = true;
    if (state.showAgeGender && activeFaces.length > 0) {
      const f = activeFaces[0];
      const gLabel = f.gender === 'female' ? 'Female' : 'Male';
      const gConf = Math.round((f.genderProbability || 0.8) * 100);
      els.demographicsTag.hidden = false;
      els.demographicsTag.className = `demo-tag ${f.gender}`;
      els.demographicsTag.textContent = `${gLabel} (${gConf}%) · ${formatAgeRange(f.age)}`;
    } else {
      els.demographicsTag.hidden = true;
    }
    els.scoreNumber.textContent = '--';
    els.scoreRingProgress.style.strokeDashoffset = SCORE_RING_CIRCUMFERENCE;
    els.scoreRingProgress.style.stroke = '#64748b';
    els.coachingHeadline.textContent = headline;
    els.coachingTip.textContent = tip;
    state.badPostureStartMs = null;
    return;
  }

  const focused = ensureValidSelectedPerson(evaluated);
  const analysis = focused.analysis;

  // Group-level status for viewport border + audio alerts
  const badPeople = evaluated.filter((p) => p.analysis.status === 'bad');
  const warnPeople = evaluated.filter((p) => p.analysis.status === 'warn');
  const groupStatus = badPeople.length > 0 ? 'bad' : warnPeople.length > 0 ? 'warn' : 'good';

  if (trackSession && groupStatus === 'bad' && !manager.isCalibrating) {
    if (!state.badPostureStartMs) {
      state.badPostureStartMs = now;
    }
    const elapsedBadSec = (now - state.badPostureStartMs) / 1000;
    const cooldownElapsedSec = (now - state.lastAlertMs) / 1000;

    if (
      elapsedBadSec >= state.alertGraceSeconds &&
      cooldownElapsedSec >= Math.max(8, state.alertGraceSeconds + 3)
    ) {
      state.lastAlertMs = now;
      state.session.alertsCount += 1;
      els.statAlerts.textContent = String(state.session.alertsCount);
      audio.playSlouchChime();
    }
  } else {
    state.badPostureStartMs = null;
  }

  els.cameraCard.className = `camera-card state-${groupStatus}`;

  if (manager.isCalibrating) {
    setStatusBadge('neutral', 'Calibrating...');
  } else if (count === 1) {
    const singleLabels = { good: 'Good Posture', warn: 'Slight Drift', bad: 'Slouching — Sit Tall' };
    setStatusBadge(analysis.status, singleLabels[analysis.status]);
  } else if (badPeople.length > 0) {
    setStatusBadge('bad', `${badPeople.length} of ${count} Slouching`);
  } else if (warnPeople.length > 0) {
    setStatusBadge('warn', `${warnPeople.length} of ${count} Drifting`);
  } else {
    setStatusBadge('good', `All ${count} Good Posture`);
  }

  // Focused person badge, demographics pill & score gauge
  els.personFocusTag.hidden = count <= 1;
  els.personFocusTag.textContent = focused.label;

  if (state.showAgeGender && focused.demographics?.ageRange && focused.demographics?.genderLabel) {
    const d = focused.demographics;
    els.demographicsTag.hidden = false;
    els.demographicsTag.className = `demo-tag ${d.gender}`;
    els.demographicsTag.textContent = `${d.genderLabel} (${d.genderConfidence}%) · ${d.ageRange}`;
  } else if (state.showAgeGender && state.mode === 'webcam') {
    els.demographicsTag.hidden = false;
    els.demographicsTag.className = 'demo-tag';
    els.demographicsTag.textContent = state.ageGenderReady ? 'Scanning face...' : 'Loading age AI...';
  } else {
    els.demographicsTag.hidden = true;
  }

  const score = analysis.score;
  const offset = SCORE_RING_CIRCUMFERENCE * (1 - score / 100);
  const ringColors = { good: '#10b981', warn: '#f59e0b', bad: '#f43f5e' };

  els.scoreNumber.textContent = String(score);
  els.scoreRingProgress.style.strokeDashoffset = String(offset);
  els.scoreRingProgress.style.stroke = ringColors[analysis.status] || '#38bdf8';

  els.coachingHeadline.textContent = analysis.headline;
  els.coachingTip.textContent = analysis.tip;

  analysis.metrics.forEach((m, i) => {
    const nameEl = document.getElementById(`metricName${i}`);
    const valEl = document.getElementById(`metricVal${i}`);
    const barEl = document.getElementById(`metricBar${i}`);
    const hintEl = document.getElementById(`metricHint${i}`);

    if (!nameEl) return;
    nameEl.textContent = m.name;
    valEl.textContent = m.valueText;
    valEl.className = `metric-val mono ${m.state}`;
    barEl.style.width = `${m.fillPct}%`;
    barEl.className = `metric-bar-fill ${m.state}`;
    hintEl.textContent = m.hint;
  });

  if (!trackSession) return;

  // Track group average score over session
  const avgScore = Math.round(evaluated.reduce((s, p) => s + p.analysis.score, 0) / count);

  if (now - state.session.lastStatTickMs >= 500) {
    const dtSec = Math.min(2, (now - state.session.lastStatTickMs) / 1000);
    state.session.lastStatTickMs = now;
    state.session.activeSeconds += dtSec;

    if (groupStatus === 'good') {
      state.session.goodSeconds += dtSec;
      state.session.streakSeconds += dtSec;
    } else if (groupStatus === 'bad') {
      state.session.streakSeconds = 0;
    }

    els.statDuration.textContent = formatTime(state.session.activeSeconds);
    const pct =
      state.session.activeSeconds > 0
        ? Math.round((state.session.goodSeconds / state.session.activeSeconds) * 100)
        : 0;
    els.statGoodPct.textContent = `${pct}%`;
    els.statStreak.textContent = formatTime(state.session.streakSeconds);
  }

  if (now - state.session.lastHistorySampleMs >= 1000) {
    state.session.lastHistorySampleMs = now;
    state.session.history.push({ t: now, score: avgScore, status: groupStatus });
    if (state.session.history.length > 120) {
      state.session.history.shift();
    }
    els.chartEmpty.style.display = state.session.history.length >= 2 ? 'none' : 'grid';
    drawHistoryChart(els.historyChart, state.session.history);
  }
}

function updateCalibrationBadge() {
  const calibrated = manager.hasCalibration();
  els.baselineTag.textContent = calibrated ? 'Personal Baseline Active' : 'Default Baseline';
  els.baselineTag.className = calibrated ? 'baseline-tag calibrated' : 'baseline-tag';
  els.calibrateLabel.textContent = calibrated ? 'Recalibrate' : 'Calibrate';
  els.btnResetCalibration.hidden = !calibrated;
}

function startCalibrationFlow() {
  if ((state.mode !== 'webcam' && state.mode !== 'demo') || state.countdownTimerId) return;
  audio.ensureContext();

  let remaining = 3;
  els.calibrationOverlay.hidden = false;
  els.calibrationCount.textContent = String(remaining);
  els.calibrationMsg.textContent =
    state.latestEvaluatedPeople.length > 1
      ? 'Everyone sit upright and look straight ahead to calibrate baselines'
      : manager.viewMode === 'side'
        ? 'Sit tall in side profile with ears stacked over shoulders'
        : 'Sit upright, relax your shoulders, and look straight ahead';

  audio.playCountdownTick(false);

  state.countdownTimerId = setInterval(() => {
    remaining -= 1;
    if (remaining > 0) {
      els.calibrationCount.textContent = String(remaining);
      audio.playCountdownTick(false);
    } else if (remaining === 0) {
      els.calibrationCount.textContent = 'Hold';
      els.calibrationMsg.textContent = 'Capturing upright posture baseline...';
      manager.startCalibrationCapture();
    } else {
      clearInterval(state.countdownTimerId);
      state.countdownTimerId = null;
      const ok = manager.finishCalibrationCapture();
      els.calibrationOverlay.hidden = true;

      if (ok) {
        audio.playCountdownTick(true);
        updateCalibrationBadge();
      }
    }
  }, 900);
}

function resetSessionStats() {
  state.session = {
    activeSeconds: 0,
    goodSeconds: 0,
    streakSeconds: 0,
    alertsCount: 0,
    history: [],
    lastStatTickMs: performance.now(),
    lastHistorySampleMs: 0,
  };
  els.statDuration.textContent = '00:00';
  els.statGoodPct.textContent = '--%';
  els.statStreak.textContent = '00:00';
  els.statAlerts.textContent = '0';
  els.chartEmpty.style.display = 'grid';
  drawHistoryChart(els.historyChart, []);
}

// Click directly on any person in the canvas to inspect their posture details
els.canvas.addEventListener('click', (e) => {
  if (!state.personHitBoxes.length) return;
  const rect = els.canvas.getBoundingClientRect();
  const x = e.clientX - rect.left;
  const y = e.clientY - rect.top;

  for (const box of state.personHitBoxes) {
    if (x >= box.x && x <= box.x + box.w && y >= box.y && y <= box.y + box.h) {
      state.selectedPersonKey = box.key;
      if (state.mode === 'photo') {
        renderUploadedPhoto();
      } else {
        renderPeopleRoster(state.latestEvaluatedPeople);
      }
      break;
    }
  }
});

// Event Listeners
els.btnStartCamera.addEventListener('click', () => startWebcamMode());
els.btnDemoMode.addEventListener('click', startDemoMode);
els.btnStopCamera.addEventListener('click', () => stopMonitoring(true));
els.btnTakePhoto.addEventListener('click', capturePosturePhoto);
els.btnTimedPhoto.addEventListener('click', startTimedPhotoFlow);
els.btnCalibrate.addEventListener('click', startCalibrationFlow);

const triggerPhotoUpload = () => {
  els.photoFileInput.value = '';
  els.photoFileInput.click();
};
els.btnUploadPhotoStart.addEventListener('click', triggerPhotoUpload);
els.btnUploadPhotoBar.addEventListener('click', triggerPhotoUpload);
els.photoFileInput.addEventListener('change', (e) => {
  const file = e.target.files?.[0];
  if (file) analyzeUploadedPhoto(file);
});

els.cameraSelect.addEventListener('change', (e) => {
  startWebcamMode(e.target.value);
});

els.btnResetCalibration.addEventListener('click', () => {
  manager.clearCalibration();
  updateCalibrationBadge();
});

els.btnClearSnapshots.addEventListener('click', () => {
  state.snapshots = [];
  renderSnapshotsGrid();
});

els.btnResetSession.addEventListener('click', resetSessionStats);

els.btnToggleAgeGender.addEventListener('click', () => {
  state.showAgeGender = !state.showAgeGender;
  els.btnToggleAgeGender.setAttribute('aria-pressed', String(state.showAgeGender));
  if (state.showAgeGender && state.mode === 'webcam' && !state.ageGenderReady && !state.ageGenderInitStarted) {
    state.ageGenderInitStarted = true;
    ensureAgeGenderEngine().catch(() => {
      state.ageGenderInitStarted = false;
    });
  }
  if (state.mode === 'photo') renderUploadedPhoto();
});

els.btnToggleOverlay.addEventListener('click', () => {
  state.showSkeleton = !state.showSkeleton;
  els.btnToggleOverlay.setAttribute('aria-pressed', String(state.showSkeleton));
  if (state.mode === 'photo') renderUploadedPhoto();
});

els.btnToggleMirror.addEventListener('click', () => {
  state.mirror = !state.mirror;
  els.btnToggleMirror.setAttribute('aria-pressed', String(state.mirror));
});

// Multi-Person vs Single (HD) mode switch
els.personModeButtons.forEach((btn) => {
  btn.addEventListener('click', async () => {
    const nextMode = btn.dataset.personMode;
    if (nextMode === state.personMode) return;
    state.personMode = nextMode;

    els.personModeButtons.forEach((b) => {
      const active = b.dataset.personMode === nextMode;
      b.classList.toggle('active', active);
      b.setAttribute('aria-pressed', String(active));
    });

    manager.resetTracks();
    state.latestRawPeople = [];
    state.latestEvaluatedPeople = [];
    state.selectedPersonKey = null;

    if (state.mode === 'webcam') {
      const label = nextMode === 'multi' ? 'MoveNet Multi-Person AI' : 'MoveNet Thunder HD AI';
      showAiToast(`Switching to ${label}...`);
      els.sessionStatusText.textContent =
        nextMode === 'multi' ? 'Monitoring multiple people live' : 'Monitoring single person (HD)';
      try {
        await ensureDetector(nextMode);
        hideAiToast();
      } catch (err) {
        showAiToast(`Failed to switch model: ${err.message || err}`, true);
      }
    } else if (state.mode === 'photo' && state.uploadedImage) {
      els.loadingOverlay.hidden = false;
      els.loadingText.textContent = 'Re-analyzing photo...';
      try {
        await ensureDetector(nextMode);
        const iw = state.uploadedImage.naturalWidth || state.uploadedImage.width;
        const ih = state.uploadedImage.naturalHeight || state.uploadedImage.height;
        const { cw, ch } = captureSourceToDetectCanvas(state.uploadedImage, iw, ih, 640);
        state.uploadedRawPeople = await detectPeopleOnCanvas(cw, ch);
        els.loadingOverlay.hidden = true;
        renderUploadedPhoto();
      } catch (err) {
        els.loadingOverlay.hidden = true;
        showAiToast(`Re-analysis error: ${err.message || err}`, true);
      }
    }
  });
});

els.viewButtons.forEach((btn) => {
  btn.addEventListener('click', () => {
    const view = btn.dataset.view;
    manager.setViewMode(view);

    els.viewButtons.forEach((b) => {
      const active = b.dataset.view === view;
      b.classList.toggle('active', active);
      b.setAttribute('aria-pressed', String(active));
    });

    els.viewModeBadge.textContent = view === 'side' ? 'Side View' : 'Front View';
    updateCalibrationBadge();
    if (state.mode === 'photo') renderUploadedPhoto();
  });
});

els.demoPoseButtons.forEach((btn) => {
  btn.addEventListener('click', () => {
    state.demoPose = btn.dataset.demoPose;
    manager.resetTracks();
    state.selectedPersonKey = null;
    els.demoPoseButtons.forEach((b) => b.classList.toggle('active', b === btn));
  });
});

els.toggleSound.addEventListener('change', (e) => {
  audio.setEnabled(e.target.checked);
});

els.sensitivitySelect.addEventListener('change', (e) => {
  manager.setSensitivity(e.target.value);
  if (state.mode === 'photo') renderUploadedPhoto();
});

els.alertDelayRange.addEventListener('input', (e) => {
  state.alertGraceSeconds = Number(e.target.value);
  els.alertDelayValue.textContent = `${state.alertGraceSeconds}s`;
});

window.addEventListener('resize', () => {
  drawHistoryChart(els.historyChart, state.session.history);
  if (state.mode === 'photo') renderUploadedPhoto();
});
