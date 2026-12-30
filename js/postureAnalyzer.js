/**
 * Biomechanical posture analyzer supporting Front View (desk webcam) and Side View (profile).
 * Uses aspect-ratio-corrected geometry, EMA smoothing, and optional personal calibration.
 */

const SENSITIVITY_FACTORS = {
  relaxed: 1.35,
  balanced: 1.0,
  strict: 0.72,
};

function clamp(val, min, max) {
  return Math.max(min, Math.min(max, val));
}

function lerp(prev, next, alpha) {
  if (prev === null || prev === undefined || Number.isNaN(prev)) return next;
  return prev + (next - prev) * alpha;
}

function radToDeg(rad) {
  return (rad * 180) / Math.PI;
}

export class PostureAnalyzer {
  constructor() {
    this.viewMode = 'front'; // 'front' | 'side'
    this.sensitivity = 'balanced';
    this.smoothingAlpha = 0.22;

    this.baseline = {
      front: null,
      side: null,
    };

    this.smoothed = {};
    this.isCalibrating = false;
    this.calibrationSamples = [];
  }

  setViewMode(mode) {
    if (mode === 'front' || mode === 'side') {
      this.viewMode = mode;
      this.smoothed = {};
    }
  }

  setSensitivity(level) {
    if (SENSITIVITY_FACTORS[level]) {
      this.sensitivity = level;
    }
  }

  hasCalibration() {
    return Boolean(this.baseline[this.viewMode]);
  }

  clearCalibration() {
    this.baseline[this.viewMode] = null;
  }

  startCalibrationCapture() {
    this.isCalibrating = true;
    this.calibrationSamples = [];
  }

  finishCalibrationCapture() {
    this.isCalibrating = false;
    if (this.calibrationSamples.length < 3) {
      return false;
    }

    const keys = Object.keys(this.calibrationSamples[0]);
    const avg = {};
    for (const key of keys) {
      const vals = this.calibrationSamples
        .map((s) => s[key])
        .filter((v) => typeof v === 'number' && !Number.isNaN(v));
      avg[key] = vals.length ? vals.reduce((a, b) => a + b, 0) / vals.length : null;
    }

    this.baseline[this.viewMode] = avg;
    this.calibrationSamples = [];
    return true;
  }

  /**
   * Convert normalized MediaPipe landmark to aspect-corrected space (height = 1.0, width = aspect).
   */
  toAspectPoint(lm, aspect) {
    return {
      x: lm.x * aspect,
      y: lm.y,
      v: lm.visibility !== undefined ? lm.visibility : 1.0,
    };
  }

  /**
   * Evaluate a single frame's pose landmarks.
   * @param {Array} landmarks - 33 MediaPipe PoseLandmarker normalized landmarks
   * @param {number} frameWidth
   * @param {number} frameHeight
   */
  analyze(landmarks, frameWidth, frameHeight) {
    if (!landmarks || landmarks.length < 25) {
      return {
        detected: false,
        status: 'missing',
        score: null,
        headline: 'No person detected',
        tip: 'Step into the camera frame so your head and shoulders are clearly visible.',
        metrics: [],
        guides: null,
      };
    }

    const aspect = frameHeight > 0 ? frameWidth / frameHeight : 16 / 9;
    return this.viewMode === 'side'
      ? this.analyzeSideView(landmarks, aspect)
      : this.analyzeFrontView(landmarks, aspect);
  }

  analyzeFrontView(landmarks, aspect) {
    const nose = this.toAspectPoint(landmarks[0], aspect);
    const lEye = this.toAspectPoint(landmarks[2], aspect);
    const rEye = this.toAspectPoint(landmarks[5], aspect);
    const lEar = this.toAspectPoint(landmarks[7], aspect);
    const rEar = this.toAspectPoint(landmarks[8], aspect);
    const lShoulder = this.toAspectPoint(landmarks[11], aspect);
    const rShoulder = this.toAspectPoint(landmarks[12], aspect);

    if (nose.v < 0.12 && lShoulder.v < 0.12 && rShoulder.v < 0.12) {
      return {
        detected: false,
        status: 'missing',
        score: null,
        headline: 'No person detected',
        tip: 'Sit in front of the camera with good lighting so your face and shoulders are visible.',
        metrics: [],
        guides: null,
      };
    }

    const shoulderDx = lShoulder.x - rShoulder.x;
    const shoulderDy = lShoulder.y - rShoulder.y;
    const shoulderWidth = Math.hypot(shoulderDx, shoulderDy);

    if (shoulderWidth < 0.04) {
      return {
        detected: false,
        status: 'missing',
        score: null,
        headline: 'Move closer or face camera',
        tip: 'Switch to Side View if you are sitting sideways, or face the camera squarely.',
        metrics: [],
        guides: null,
      };
    }

    const lowShoulderVis = lShoulder.v < 0.3 || rShoulder.v < 0.3;

    const shoulderMid = {
      x: (lShoulder.x + rShoulder.x) / 2,
      y: (lShoulder.y + rShoulder.y) / 2,
    };

    // Prefer ears for head line, fall back to eyes if ears are occluded by hair/headphones
    const useEars = lEar.v > 0.25 && rEar.v > 0.25;
    const headLeft = useEars ? lEar : lEye;
    const headRight = useEars ? rEar : rEye;
    const headMid = {
      x: (headLeft.x + headRight.x) / 2,
      y: (headLeft.y + headRight.y) / 2,
    };

    // 1. Shoulder tilt angle from horizontal (degrees)
    let rawShoulderTilt = radToDeg(Math.atan2(rShoulder.y - lShoulder.y, rShoulder.x - lShoulder.x));
    // Normalize into [-90, 90]
    if (rawShoulderTilt > 90) rawShoulderTilt -= 180;
    if (rawShoulderTilt < -90) rawShoulderTilt += 180;

    // 2. Head lateral tilt angle from horizontal (degrees)
    let rawHeadTilt = radToDeg(Math.atan2(headRight.y - headLeft.y, headRight.x - headLeft.x));
    if (rawHeadTilt > 90) rawHeadTilt -= 180;
    if (rawHeadTilt < -90) rawHeadTilt += 180;

    // 3. Vertical neck elevation ratio (higher = taller neck / sitting upright; lower = slouching / forward head)
    const earElevationRatio = (shoulderMid.y - headMid.y) / shoulderWidth;
    const noseElevationRatio = (shoulderMid.y - nose.y) / shoulderWidth;
    const rawNeckRatio = earElevationRatio * 0.65 + noseElevationRatio * 0.35;

    // 4. Apparent scale (shoulder width relative to frame height) -> increases when leaning closer to screen
    const rawScale = shoulderWidth;

    // 5. Lateral torso/head centering offset
    const rawCenterOffset = (headMid.x - shoulderMid.x) / shoulderWidth;

    // Apply EMA smoothing
    const a = this.smoothingAlpha;
    this.smoothed.shoulderTilt = lerp(this.smoothed.shoulderTilt, rawShoulderTilt, a);
    this.smoothed.headTilt = lerp(this.smoothed.headTilt, rawHeadTilt, a);
    this.smoothed.neckRatio = lerp(this.smoothed.neckRatio, rawNeckRatio, a);
    this.smoothed.scale = lerp(this.smoothed.scale, rawScale, a);
    this.smoothed.centerOffset = lerp(this.smoothed.centerOffset, rawCenterOffset, a);

    if (this.isCalibrating) {
      this.calibrationSamples.push({
        shoulderTilt: clamp(this.smoothed.shoulderTilt, -4, 4),
        headTilt: clamp(this.smoothed.headTilt, -4, 4),
        neckRatio: this.smoothed.neckRatio,
        scale: this.smoothed.scale,
        centerOffset: clamp(this.smoothed.centerOffset, -0.06, 0.06),
      });
    }

    const base = this.baseline.front;
    const factor = SENSITIVITY_FACTORS[this.sensitivity];

    // Defaults if uncalibrated (ergonomic average desk seating proportions)
    const refNeckRatio = base ? base.neckRatio : 0.44;
    const refScale = base ? base.scale : 0.48;
    const refShoulderTilt = base ? base.shoulderTilt : 0;
    const refHeadTilt = base ? base.headTilt : 0;

    // Compute deviations
    // Slouch drop: positive percentage when head drops lower relative to shoulders
    const neckDropPct = Math.max(0, ((refNeckRatio - this.smoothed.neckRatio) / refNeckRatio) * 100);
    const shoulderTiltAbs = Math.abs(this.smoothed.shoulderTilt - refShoulderTilt);
    const headTiltAbs = Math.abs(this.smoothed.headTilt - refHeadTilt);
    // Leaning closer increases apparent shoulder width over baseline
    const leanClosePct = base
      ? Math.max(0, ((this.smoothed.scale - refScale) / refScale) * 100)
      : Math.max(0, ((this.smoothed.scale - 0.62) / 0.62) * 100);

    // Thresholds scaled by sensitivity
    const tSlouchWarn = 11 * factor;
    const tSlouchBad = 21 * factor;
    const tShoulderWarn = 4.5 * factor;
    const tShoulderBad = 8.5 * factor;
    const tHeadWarn = 7.0 * factor;
    const tHeadBad = 13.0 * factor;
    const tLeanWarn = 12 * factor;
    const tLeanBad = 24 * factor;

    // Sub-scores (0 to 100)
    const slouchScore = clamp(100 - (neckDropPct / (tSlouchBad * 1.25)) * 100, 0, 100);
    const shoulderScore = clamp(100 - (shoulderTiltAbs / (tShoulderBad * 1.35)) * 100, 0, 100);
    const headTiltScore = clamp(100 - (headTiltAbs / (tHeadBad * 1.35)) * 100, 0, 100);
    const leanScore = clamp(100 - (leanClosePct / (tLeanBad * 1.35)) * 100, 0, 100);

    // Weighted overall score (slouch/neck weighs highest)
    const overallScore = Math.round(
      slouchScore * 0.44 +
      shoulderScore * 0.24 +
      headTiltScore * 0.16 +
      leanScore * 0.16
    );

    const slouchState = neckDropPct >= tSlouchBad ? 'bad' : neckDropPct >= tSlouchWarn ? 'warn' : 'good';
    const shoulderState = shoulderTiltAbs >= tShoulderBad ? 'bad' : shoulderTiltAbs >= tShoulderWarn ? 'warn' : 'good';
    const headState = headTiltAbs >= tHeadBad ? 'bad' : headTiltAbs >= tHeadWarn ? 'warn' : 'good';
    const leanState = leanClosePct >= tLeanBad ? 'bad' : leanClosePct >= tLeanWarn ? 'warn' : 'good';

    // Determine primary status
    let status = 'good';
    if (overallScore < 65 || slouchState === 'bad' || shoulderState === 'bad') {
      status = 'bad';
    } else if (overallScore < 82 || slouchState === 'warn' || shoulderState === 'warn' || headState === 'bad' || leanState === 'bad') {
      status = 'warn';
    }

    // Coaching message tailored to the worst issue
    const issues = [
      {
        key: 'slouch',
        severity: neckDropPct / tSlouchBad,
        state: slouchState,
        headline: 'Slouching detected',
        tip: 'Lengthen your spine, lift your chest gently, and pull your chin back over your shoulders.',
      },
      {
        key: 'shoulder',
        severity: shoulderTiltAbs / tShoulderBad,
        state: shoulderState,
        headline: 'Uneven shoulders',
        tip:
          this.smoothed.shoulderTilt - refShoulderTilt > 0
            ? 'Your shoulders are tilted — relax and level them evenly without leaning on one elbow.'
            : 'Your shoulders are leaning slightly — drop any raised shoulder and sit centered.',
      },
      {
        key: 'head',
        severity: headTiltAbs / tHeadBad,
        state: headState,
        headline: 'Head tilted sideways',
        tip: 'Bring your ears level and keep your gaze straight ahead at monitor height.',
      },
      {
        key: 'lean',
        severity: leanClosePct / tLeanBad,
        state: leanState,
        headline: 'Leaning toward screen',
        tip: 'Sit back against your chair backrest and keep roughly an arm’s length from the display.',
      },
    ];

    issues.sort((x, y) => y.severity - x.severity);
    const worst = issues[0];

    let headline = 'Excellent posture';
    let tip = lowShoulderVis
      ? 'Posture looks good! Tip: angle your camera down slightly so both shoulders stay fully in frame.'
      : base
        ? 'Your head and shoulders match your calibrated upright baseline.'
        : 'Alignment looks strong! Click Calibrate while sitting upright for personalized tracking.';

    if (status !== 'good' && worst.state !== 'good') {
      headline = status === 'warn' ? `Slight drift: ${worst.headline.toLowerCase()}` : worst.headline;
      tip = worst.tip;
    }

    const metrics = [
      {
        name: 'Neck & Slouch',
        valueText: neckDropPct < 2 ? 'Upright' : `-${Math.round(neckDropPct)}% drop`,
        fillPct: Math.round(slouchScore),
        state: slouchState,
        hint: base ? 'Compared against your calibrated upright height' : 'Vertical head-to-shoulder lift ratio',
      },
      {
        name: 'Shoulder Level',
        valueText: `${shoulderTiltAbs.toFixed(1)}°`,
        fillPct: Math.round(shoulderScore),
        state: shoulderState,
        hint: shoulderTiltAbs < tShoulderWarn ? 'Shoulders balanced horizontally' : 'Try leveling both shoulders evenly',
      },
      {
        name: 'Head Tilt',
        valueText: `${headTiltAbs.toFixed(1)}°`,
        fillPct: Math.round(headTiltScore),
        state: headState,
        hint: headTiltAbs < tHeadWarn ? 'Head centered and level' : 'Keep ears level with the horizon',
      },
      {
        name: 'Screen Distance',
        valueText: leanClosePct < 4 ? 'Optimal' : `+${Math.round(leanClosePct)}% closer`,
        fillPct: Math.round(leanScore),
        state: leanState,
        hint: base ? 'Detects leaning forward toward your display' : 'Calibrate for accurate forward-lean tracking',
      },
    ];

    return {
      detected: true,
      status,
      score: overallScore,
      headline,
      tip,
      metrics,
      guides: {
        mode: 'front',
        shoulderMidNorm: {
          x: (landmarks[11].x + landmarks[12].x) / 2,
          y: (landmarks[11].y + landmarks[12].y) / 2,
        },
        headMidNorm: {
          x: (useEars ? (landmarks[7].x + landmarks[8].x) : (landmarks[2].x + landmarks[5].x)) / 2,
          y: (useEars ? (landmarks[7].y + landmarks[8].y) : (landmarks[2].y + landmarks[5].y)) / 2,
        },
        shoulderTiltDeg: shoulderTiltAbs,
        status,
      },
    };
  }

  analyzeSideView(landmarks, aspect) {
    // Pick the better-visible side of the body
    const leftVis =
      (landmarks[7].visibility ?? 1) +
      (landmarks[11].visibility ?? 1) +
      (landmarks[23].visibility ?? 0.5);
    const rightVis =
      (landmarks[8].visibility ?? 1) +
      (landmarks[12].visibility ?? 1) +
      (landmarks[24].visibility ?? 0.5);

    const isLeft = leftVis >= rightVis;
    const earIdx = isLeft ? 7 : 8;
    const shoulderIdx = isLeft ? 11 : 12;
    const hipIdx = isLeft ? 23 : 24;

    const ear = this.toAspectPoint(landmarks[earIdx], aspect);
    const shoulder = this.toAspectPoint(landmarks[shoulderIdx], aspect);
    const hip = this.toAspectPoint(landmarks[hipIdx], aspect);
    const nose = this.toAspectPoint(landmarks[0], aspect);

    if (ear.v < 0.15 && shoulder.v < 0.15) {
      return {
        detected: false,
        status: 'missing',
        score: null,
        headline: 'Side profile not clear',
        tip: 'Sit sideways so your ear and shoulder are clearly visible, or switch to Front View.',
        metrics: [],
        guides: null,
      };
    }

    // Neck inclination angle: deviation of ear-to-shoulder vector from vertical upward (0 deg = ear directly over shoulder)
    const neckDx = ear.x - shoulder.x;
    const neckDy = shoulder.y - ear.y; // positive when ear is above shoulder
    const rawNeckAngle = radToDeg(Math.atan2(Math.abs(neckDx), Math.max(0.01, neckDy)));

    // Facing direction sign: nose.x - ear.x indicates which way person faces
    const facingDir = nose.x >= ear.x ? 1 : -1;
    // Signed forward head displacement (positive = ear forward of shoulder in facing direction)
    const signedForwardHeadDeg = radToDeg(Math.atan2((ear.x - shoulder.x) * facingDir, Math.max(0.01, neckDy)));

    // Torso inclination angle (if hip visible)
    const hasHip = hip.v > 0.35 && hip.y > shoulder.y + 0.08;
    const rawTorsoAngle = hasHip
      ? radToDeg(Math.atan2(Math.abs(shoulder.x - hip.x), Math.max(0.01, hip.y - shoulder.y)))
      : 0;

    // Chin/Head pitch (nose vs ear vertical alignment)
    const headHoriz = Math.max(0.01, Math.abs(nose.x - ear.x));
    const rawChinPitch = radToDeg(Math.atan2(nose.y - ear.y, headHoriz));

    const a = this.smoothingAlpha;
    this.smoothed.neckAngle = lerp(this.smoothed.neckAngle, rawNeckAngle, a);
    this.smoothed.forwardHeadDeg = lerp(this.smoothed.forwardHeadDeg, signedForwardHeadDeg, a);
    this.smoothed.torsoAngle = lerp(this.smoothed.torsoAngle, rawTorsoAngle, a);
    this.smoothed.chinPitch = lerp(this.smoothed.chinPitch, rawChinPitch, a);

    if (this.isCalibrating) {
      this.calibrationSamples.push({
        neckAngle: this.smoothed.neckAngle,
        forwardHeadDeg: this.smoothed.forwardHeadDeg,
        torsoAngle: this.smoothed.torsoAngle,
        chinPitch: this.smoothed.chinPitch,
      });
    }

    const base = this.baseline.side;
    const factor = SENSITIVITY_FACTORS[this.sensitivity];

    const neckDev = base
      ? Math.max(0, this.smoothed.neckAngle - base.neckAngle)
      : this.smoothed.neckAngle;
    const torsoDev = base && hasHip
      ? Math.max(0, this.smoothed.torsoAngle - base.torsoAngle)
      : this.smoothed.torsoAngle;
    const chinDev = base
      ? Math.abs(this.smoothed.chinPitch - base.chinPitch)
      : Math.max(0, Math.abs(this.smoothed.chinPitch - 8) - 8);

    const tNeckWarn = (base ? 9 : 16) * factor;
    const tNeckBad = (base ? 17 : 26) * factor;
    const tTorsoWarn = (base ? 8 : 12) * factor;
    const tTorsoBad = (base ? 16 : 22) * factor;
    const tChinWarn = 12 * factor;
    const tChinBad = 22 * factor;

    const neckScore = clamp(100 - (neckDev / (tNeckBad * 1.3)) * 100, 0, 100);
    const torsoScore = hasHip
      ? clamp(100 - (torsoDev / (tTorsoBad * 1.3)) * 100, 0, 100)
      : 92;
    const chinScore = clamp(100 - (chinDev / (tChinBad * 1.35)) * 100, 0, 100);

    const overallScore = hasHip
      ? Math.round(neckScore * 0.5 + torsoScore * 0.32 + chinScore * 0.18)
      : Math.round(neckScore * 0.72 + chinScore * 0.28);

    const neckState = neckDev >= tNeckBad ? 'bad' : neckDev >= tNeckWarn ? 'warn' : 'good';
    const torsoState = !hasHip ? 'good' : torsoDev >= tTorsoBad ? 'bad' : torsoDev >= tTorsoWarn ? 'warn' : 'good';
    const chinState = chinDev >= tChinBad ? 'bad' : chinDev >= tChinWarn ? 'warn' : 'good';

    let status = 'good';
    if (overallScore < 65 || neckState === 'bad' || torsoState === 'bad') {
      status = 'bad';
    } else if (overallScore < 82 || neckState === 'warn' || torsoState === 'warn' || chinState === 'bad') {
      status = 'warn';
    }

    let headline = 'Stacked spinal alignment';
    let tip = 'Your ear is stacked cleanly over your shoulder. Great ergonomic profile!';

    if (neckState !== 'good') {
      headline = neckState === 'bad' ? 'Forward head posture' : 'Head drifting forward';
      tip = 'Draw your ears back directly above your shoulders and lengthen the back of your neck.';
    } else if (torsoState !== 'good') {
      headline = torsoState === 'bad' ? 'Upper back hunching' : 'Slight torso lean';
      tip = 'Stack your ribcage over your pelvis and sit tall against lumbar support.';
    } else if (chinState !== 'good') {
      headline = 'Head angled down/up';
      tip = 'Keep your screen at eye level so your neck stays neutral.';
    }

    const metrics = [
      {
        name: 'Forward Head Angle',
        valueText: `${this.smoothed.neckAngle.toFixed(1)}°`,
        fillPct: Math.round(neckScore),
        state: neckState,
        hint: 'Ideal: ear stacked vertically over shoulder (< 15°)',
      },
      {
        name: 'Torso Inclination',
        valueText: hasHip ? `${this.smoothed.torsoAngle.toFixed(1)}°` : 'Hip out of view',
        fillPct: Math.round(torsoScore),
        state: torsoState,
        hint: hasHip ? 'Shoulder-to-hip spinal lean angle' : 'Include hips in frame for full torso tracking',
      },
      {
        name: 'Head Pitch',
        valueText: `${Math.round(this.smoothed.chinPitch)}°`,
        fillPct: Math.round(chinScore),
        state: chinState,
        hint: 'Checks if you are looking sharply down or craning up',
      },
      {
        name: 'Spine Stack Score',
        valueText: `${overallScore}/100`,
        fillPct: overallScore,
        state: status,
        hint: 'Combined ear-shoulder-hip profile alignment',
      },
    ];

    return {
      detected: true,
      status,
      score: overallScore,
      headline,
      tip,
      metrics,
      guides: {
        mode: 'side',
        earIdx,
        shoulderIdx,
        hipIdx,
        hasHip,
        neckAngleDeg: this.smoothed.neckAngle,
        status,
      },
    };
  }
}

const PERSON_ACCENT_PALETTE = [
  '#38bdf8', // Sky
  '#a78bfa', // Violet
  '#2dd4bf', // Teal
  '#fb923c', // Orange
  '#f472b6', // Pink
  '#facc15', // Yellow
];

/**
 * Format an estimated numeric age into a clean, readable age range string (e.g. "24–30 yrs").
 */
export function formatAgeRange(age) {
  if (typeof age !== 'number' || Number.isNaN(age) || age <= 0) return null;
  const rounded = Math.round(age);
  if (rounded < 13) return 'Under 13';
  if (rounded >= 70) return '70+ yrs';
  const low = Math.max(13, rounded - 3);
  const high = low + 6;
  return `${low}–${high} yrs`;
}

/**
 * Tracks and analyzes posture independently for multiple people simultaneously (up to 6),
 * plus smoothed per-person age range & gender estimation.
 */
export class MultiPersonPostureManager {
  constructor() {
    this.viewMode = 'front';
    this.sensitivity = 'balanced';
    this.tracks = new Map(); // trackKey -> { key, analyzer, lastSeenMs, lastCenterX, accent, demographics }
    this.nextSyntheticId = 1;
    this.isCalibrating = false;
  }

  setViewMode(mode) {
    this.viewMode = mode;
    for (const t of this.tracks.values()) {
      t.analyzer.setViewMode(mode);
    }
  }

  setSensitivity(level) {
    this.sensitivity = level;
    for (const t of this.tracks.values()) {
      t.analyzer.setSensitivity(level);
    }
  }

  hasCalibration() {
    for (const t of this.tracks.values()) {
      if (t.analyzer.hasCalibration()) return true;
    }
    return false;
  }

  clearCalibration() {
    for (const t of this.tracks.values()) {
      t.analyzer.clearCalibration();
    }
  }

  startCalibrationCapture() {
    this.isCalibrating = true;
    for (const t of this.tracks.values()) {
      t.analyzer.startCalibrationCapture();
    }
  }

  finishCalibrationCapture() {
    this.isCalibrating = false;
    let anyOk = false;
    for (const t of this.tracks.values()) {
      if (t.analyzer.finishCalibrationCapture()) {
        anyOk = true;
      }
    }
    return anyOk;
  }

  resetTracks() {
    this.tracks.clear();
    this.nextSyntheticId = 1;
  }

  getCenterX(landmarks) {
    if (!landmarks || landmarks.length < 13) return 0.5;
    const ls = landmarks[11];
    const rs = landmarks[12];
    const nose = landmarks[0];
    if (ls && rs && (ls.visibility ?? 1) > 0.15 && (rs.visibility ?? 1) > 0.15) {
      return (ls.x + rs.x) / 2;
    }
    return nose ? nose.x : 0.5;
  }

  /**
   * Analyze a list of detected people: [{ trackId?, landmarks, confidence? }]
   * Returns sorted array of evaluated person records.
   */
  analyzeMany(peopleList, frameWidth, frameHeight, mirror = true, now = performance.now()) {
    const activeKeys = new Set();
    const results = [];

    if (Array.isArray(peopleList) && peopleList.length > 0) {
      const usedKeysThisFrame = new Set();

      for (const item of peopleList) {
        if (!item?.landmarks || item.landmarks.length < 25) continue;
        const cx = this.getCenterX(item.landmarks);

        // Resolve stable track key (prefer MoveNet's tracker id, else nearest existing track)
        let key = item.trackId !== undefined && item.trackId !== null ? `id:${item.trackId}` : null;

        if (!key || (!this.tracks.has(key) && usedKeysThisFrame.has(key))) {
          let bestKey = null;
          let bestDist = 0.22;
          for (const [k, t] of this.tracks.entries()) {
            if (usedKeysThisFrame.has(k)) continue;
            const d = Math.abs(t.lastCenterX - cx);
            if (d < bestDist) {
              bestDist = d;
              bestKey = k;
            }
          }
          key = bestKey || key || `p:${this.nextSyntheticId++}`;
        }

        usedKeysThisFrame.add(key);
        activeKeys.add(key);

        let track = this.tracks.get(key);
        if (!track) {
          const analyzer = new PostureAnalyzer();
          analyzer.setViewMode(this.viewMode);
          analyzer.setSensitivity(this.sensitivity);
          if (this.isCalibrating) analyzer.startCalibrationCapture();

          const accentIdx = this.tracks.size % PERSON_ACCENT_PALETTE.length;
          track = {
            key,
            analyzer,
            lastSeenMs: now,
            lastCenterX: cx,
            accent: PERSON_ACCENT_PALETTE[accentIdx],
            demographics: null,
          };
          this.tracks.set(key, track);
        }

        track.lastSeenMs = now;
        track.lastCenterX = cx;

        // If synthetic/demo demographics are provided directly on the item, apply them
        if (item.demographics) {
          track.demographics = { ...item.demographics };
        }

        const analysis = track.analyzer.analyze(item.landmarks, frameWidth, frameHeight);
        if (analysis.detected) {
          // Visual X coordinate on screen (account for mirror so Person 1 is leftmost visually)
          const screenX = mirror ? 1 - cx : cx;
          results.push({
            key,
            accent: track.accent,
            screenX,
            landmarks: item.landmarks,
            analysis,
            confidence: item.confidence ?? 100,
            demographics: track.demographics,
          });
        }
      }
    }

    // Prune tracks missing for > 2.5 seconds
    for (const [k, t] of this.tracks.entries()) {
      if (!activeKeys.has(k) && now - t.lastSeenMs > 2500) {
        this.tracks.delete(k);
      }
    }

    // Sort visually left-to-right so labels Person 1, Person 2, ... are intuitive
    results.sort((a, b) => a.screenX - b.screenX);
    results.forEach((p, idx) => {
      p.label = `Person ${idx + 1}`;
      p.shortLabel = `P${idx + 1}`;
    });

    return results;
  }

  /**
   * Match detected faces (with age & gender) to tracked people by head proximity
   * and smooth age/gender probabilities over time to prevent flickering.
   */
  applyFaceDetections(faces, evaluatedPeople, now = performance.now()) {
    if (!Array.isArray(faces) || !faces.length || !Array.isArray(evaluatedPeople) || !evaluatedPeople.length) {
      return;
    }

    const usedKeys = new Set();

    for (const face of faces) {
      let bestPerson = null;
      let bestDist = 0.28; // normalized distance tolerance

      for (const person of evaluatedPeople) {
        if (usedKeys.has(person.key)) continue;
        const nose = person.landmarks[0];
        const lEye = person.landmarks[2];
        const rEye = person.landmarks[5];
        const ls = person.landmarks[11];
        const rs = person.landmarks[12];

        let headX = face.centerX;
        let headY = face.centerY;

        if (nose && (nose.visibility ?? 0) >= 0.15) {
          headX = nose.x;
          headY = nose.y;
        } else if (lEye && rEye && (lEye.visibility ?? 0) >= 0.15 && (rEye.visibility ?? 0) >= 0.15) {
          headX = (lEye.x + rEye.x) / 2;
          headY = (lEye.y + rEye.y) / 2;
        } else if (ls && rs) {
          headX = (ls.x + rs.x) / 2;
          headY = Math.max(0.05, (ls.y + rs.y) / 2 - 0.18);
        }

        const dist = Math.hypot(face.centerX - headX, face.centerY - headY);
        if (dist < bestDist) {
          bestDist = dist;
          bestPerson = person;
        }
      }

      if (!bestPerson) continue;
      usedKeys.add(bestPerson.key);

      const track = this.tracks.get(bestPerson.key);
      if (!track) continue;

      const maleProbRaw = face.gender === 'male' ? face.genderProbability : 1 - face.genderProbability;
      const prev = track.demographics;
      const alpha = prev ? 0.28 : 1.0;

      const smoothedAge = prev ? lerp(prev.rawAge, face.age, alpha) : face.age;
      const smoothedMaleProb = prev ? lerp(prev.maleProb, maleProbRaw, alpha) : maleProbRaw;
      const isMale = smoothedMaleProb >= 0.5;
      const genderConf = Math.round((isMale ? smoothedMaleProb : 1 - smoothedMaleProb) * 100);

      track.demographics = {
        rawAge: smoothedAge,
        ageRange: formatAgeRange(smoothedAge),
        gender: isMale ? 'male' : 'female',
        genderLabel: isMale ? 'Male' : 'Female',
        genderConfidence: genderConf,
        box: face.box,
        updatedMs: now,
      };
      bestPerson.demographics = track.demographics;
    }
  }
}
