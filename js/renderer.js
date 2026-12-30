/**
 * High-DPI canvas renderer for video + multi-person ergonomic posture skeleton overlay,
 * interactive Demo Mode (solo + 3-person group), and Session History sparkline chart.
 */

const STATE_COLORS = {
  good: '#10b981',
  warn: '#f59e0b',
  bad: '#f43f5e',
  missing: '#64748b',
  neutral: '#38bdf8',
};

const UPPER_BODY_CONNECTIONS = [
  [11, 12], // shoulders
  [11, 13], [13, 15], // left arm
  [12, 14], [14, 16], // right arm
  [11, 23], [12, 24], [23, 24], // torso
  [7, 2], [2, 0], [0, 5], [5, 8], // face/ears
];

const KEY_JOINTS = [0, 7, 8, 11, 12, 13, 14, 23, 24];

export function drawVideoFrame(ctx, video, width, height, mirror) {
  ctx.save();
  if (mirror) {
    ctx.translate(width, 0);
    ctx.scale(-1, 1);
  }

  const vw = video.videoWidth || width;
  const vh = video.videoHeight || height;
  const videoRatio = vw / vh;
  const canvasRatio = width / height;

  let drawW = width;
  let drawH = height;
  let offsetX = 0;
  let offsetY = 0;

  if (videoRatio > canvasRatio) {
    drawW = height * videoRatio;
    offsetX = (width - drawW) / 2;
  } else {
    drawH = width / videoRatio;
    offsetY = (height - drawH) / 2;
  }

  ctx.drawImage(video, offsetX, offsetY, drawW, drawH);
  ctx.restore();

  return { offsetX, offsetY, drawW, drawH };
}

/**
 * Draw an uploaded still photo cleanly (contain-fit so full posture stays visible).
 */
export function drawStillImageFrame(ctx, img, width, height) {
  ctx.fillStyle = '#070a10';
  ctx.fillRect(0, 0, width, height);

  const iw = img.naturalWidth || img.width || width;
  const ih = img.naturalHeight || img.height || height;
  const imgRatio = iw / ih;
  const canvasRatio = width / height;

  let drawW = width;
  let drawH = height;
  let offsetX = 0;
  let offsetY = 0;

  if (imgRatio > canvasRatio) {
    drawH = width / imgRatio;
    offsetY = (height - drawH) / 2;
  } else {
    drawW = height * imgRatio;
    offsetX = (width - drawW) / 2;
  }

  ctx.drawImage(img, offsetX, offsetY, drawW, drawH);
  return { offsetX, offsetY, drawW, drawH };
}

/**
 * Draw crisp ergonomic posture guides, pose skeleton, and optional per-person badge.
 */
export function drawPostureOverlay(ctx, landmarks, analysis, width, height, options = {}) {
  const {
    mirror = true,
    transform = { offsetX: 0, offsetY: 0, drawW: width, drawH: height },
    showSkeleton = true,
    showDemographics = true,
    demographics = null,
    personTag = null,
    accentColor = null,
    isSelected = false,
  } = options;

  if (!landmarks) return null;

  const color = STATE_COLORS[analysis?.status] || STATE_COLORS.neutral;

  const mapPt = (lm) => {
    const rawX = transform.offsetX + lm.x * transform.drawW;
    const x = mirror ? width - rawX : rawX;
    const y = transform.offsetY + lm.y * transform.drawH;
    return { x, y, v: lm.visibility ?? 1 };
  };

  ctx.save();

  if (showSkeleton) {

  // Draw ergonomic reference guidelines
  if (analysis?.guides?.mode === 'front') {
    const ls = mapPt(landmarks[11]);
    const rs = mapPt(landmarks[12]);
    const sMid = mapPt(analysis.guides.shoulderMidNorm);
    const hMid = mapPt(analysis.guides.headMidNorm);

    ctx.setLineDash([5, 5]);
    ctx.lineWidth = 1.4;
    ctx.strokeStyle = 'rgba(255, 255, 255, 0.3)';
    ctx.beginPath();
    ctx.moveTo(Math.min(ls.x, rs.x) - 24, sMid.y);
    ctx.lineTo(Math.max(ls.x, rs.x) + 24, sMid.y);
    ctx.stroke();

    ctx.beginPath();
    ctx.moveTo(sMid.x, sMid.y + 24);
    ctx.lineTo(sMid.x, hMid.y - 38);
    ctx.stroke();
    ctx.setLineDash([]);

    ctx.strokeStyle = color;
    ctx.lineWidth = isSelected ? 3.8 : 2.8;
    ctx.beginPath();
    ctx.moveTo(sMid.x, sMid.y);
    ctx.lineTo(hMid.x, hMid.y);
    ctx.stroke();
  } else if (analysis?.guides?.mode === 'side') {
    const ear = mapPt(landmarks[analysis.guides.earIdx]);
    const sh = mapPt(landmarks[analysis.guides.shoulderIdx]);

    ctx.setLineDash([5, 5]);
    ctx.lineWidth = 1.6;
    ctx.strokeStyle = 'rgba(255, 255, 255, 0.4)';
    ctx.beginPath();
    ctx.moveTo(sh.x, sh.y + 65);
    ctx.lineTo(sh.x, ear.y - 40);
    ctx.stroke();
    ctx.setLineDash([]);

    ctx.strokeStyle = color;
    ctx.lineWidth = isSelected ? 4 : 3;
    ctx.beginPath();
    ctx.moveTo(sh.x, sh.y);
    ctx.lineTo(ear.x, ear.y);
    ctx.stroke();

    const angleTxt = `${analysis.guides.neckAngleDeg.toFixed(0)}°`;
    ctx.font = '600 12px "JetBrains Mono", monospace';
    const tw = ctx.measureText(angleTxt).width;
    ctx.fillStyle = 'rgba(11, 15, 23, 0.8)';
    ctx.beginPath();
    ctx.roundRect(sh.x + 10, sh.y - 30, tw + 12, 22, 6);
    ctx.fill();
    ctx.fillStyle = color;
    ctx.fillText(angleTxt, sh.x + 16, sh.y - 15);
  }

  // Draw skeleton bone connections
  ctx.lineWidth = isSelected ? 3 : 2.3;
  ctx.lineCap = 'round';
  ctx.strokeStyle = color;
  ctx.globalAlpha = isSelected ? 0.95 : 0.78;

  for (const [i, j] of UPPER_BODY_CONNECTIONS) {
    const a = mapPt(landmarks[i]);
    const b = mapPt(landmarks[j]);
    if (a.v < 0.15 || b.v < 0.15) continue;

    ctx.beginPath();
    ctx.moveTo(a.x, a.y);
    ctx.lineTo(b.x, b.y);
    ctx.stroke();
  }

  // Draw joint nodes
  ctx.globalAlpha = 1;
  for (const idx of KEY_JOINTS) {
    const pt = mapPt(landmarks[idx]);
    if (pt.v < 0.15) continue;

    ctx.beginPath();
    ctx.arc(pt.x, pt.y, idx === 11 || idx === 12 || idx === 7 || idx === 8 ? 5 : 3.8, 0, Math.PI * 2);
    ctx.fillStyle = '#0b0f17';
    ctx.fill();
    ctx.lineWidth = 2.3;
    ctx.strokeStyle = color;
    ctx.stroke();
  }
  } // end showSkeleton

  // Draw subtle face frame corners if face box is available
  if (showDemographics && demographics?.box) {
    const b = demographics.box;
    const bxRaw = transform.offsetX + b.x * transform.drawW;
    const bw = b.w * transform.drawW;
    const bh = b.h * transform.drawH;
    const bx = mirror ? width - bxRaw - bw : bxRaw;
    const by = transform.offsetY + b.y * transform.drawH;
    const corner = Math.max(10, Math.min(20, bw * 0.22));
    const genderColor = demographics.gender === 'female' ? '#f472b6' : '#38bdf8';

    ctx.strokeStyle = genderColor;
    ctx.lineWidth = 2;
    ctx.globalAlpha = 0.78;
    ctx.beginPath();
    // top-left
    ctx.moveTo(bx, by + corner); ctx.lineTo(bx, by); ctx.lineTo(bx + corner, by);
    // top-right
    ctx.moveTo(bx + bw - corner, by); ctx.lineTo(bx + bw, by); ctx.lineTo(bx + bw, by + corner);
    // bottom-left
    ctx.moveTo(bx, by + bh - corner); ctx.lineTo(bx, by + bh); ctx.lineTo(bx + corner, by + bh);
    // bottom-right
    ctx.moveTo(bx + bw - corner, by + bh); ctx.lineTo(bx + bw, by + bh); ctx.lineTo(bx + bw, by + bh - corner);
    ctx.stroke();
    ctx.globalAlpha = 1;
  }

  // Floating per-person pill badge above head (posture + age range & gender)
  let hitBox = null;
  if ((personTag || (showDemographics && demographics)) && analysis?.detected) {
    const nose = mapPt(landmarks[0]);
    const ls = mapPt(landmarks[11]);
    const rs = mapPt(landmarks[12]);
    const headX = nose.v >= 0.15 ? nose.x : (ls.x + rs.x) / 2;
    const headY = nose.v >= 0.15 ? nose.y : Math.min(ls.y, rs.y) - 50;

    const statusWord = analysis.status === 'good' ? 'Good' : analysis.status === 'warn' ? 'Drift' : 'Slouch';
    const line1 = personTag ? `${personTag} · ${analysis.score} ${statusWord}` : `${analysis.score} ${statusWord}`;
    const hasDemo = showDemographics && demographics?.ageRange && demographics?.genderLabel;
    const line2 = hasDemo ? `${demographics.genderLabel} · ${demographics.ageRange}` : null;

    ctx.font = '700 12px "Inter", system-ui, sans-serif';
    const w1 = ctx.measureText(line1).width;
    ctx.font = '600 11px "Inter", system-ui, sans-serif';
    const w2 = line2 ? ctx.measureText(line2).width : 0;

    const pillW = Math.max(w1 + 26, w2 + 22);
    const pillH = line2 ? 44 : 26;
    const pillX = Math.max(10, Math.min(width - pillW - 10, headX - pillW / 2));
    const pillY = Math.max(54, headY - (line2 ? 84 : 64));

    ctx.fillStyle = isSelected ? 'rgba(11, 15, 23, 0.92)' : 'rgba(11, 15, 23, 0.82)';
    ctx.strokeStyle = isSelected ? (accentColor || '#38bdf8') : color;
    ctx.lineWidth = isSelected ? 2.2 : 1.4;
    ctx.beginPath();
    ctx.roundRect(pillX, pillY, pillW, pillH, 12);
    ctx.fill();
    ctx.stroke();

    // Status dot + line 1
    ctx.beginPath();
    ctx.arc(pillX + 11, pillY + 13, 4, 0, Math.PI * 2);
    ctx.fillStyle = color;
    ctx.fill();

    ctx.font = '700 12px "Inter", system-ui, sans-serif';
    ctx.fillStyle = '#f8fafc';
    ctx.fillText(line1, pillX + 19, pillY + 17);

    // Line 2: Gender + Age Range
    if (line2) {
      ctx.font = '600 11px "Inter", system-ui, sans-serif';
      ctx.fillStyle = demographics.gender === 'female' ? '#f9a8d4' : '#7dd3fc';
      ctx.fillText(line2, pillX + 11, pillY + 34);
    }

    hitBox = {
      x: Math.min(pillX, Math.min(ls.x, rs.x) - 20),
      y: pillY,
      w: Math.max(pillW, Math.abs(ls.x - rs.x) + 40),
      h: Math.max(160, Math.max(ls.y, rs.y) - pillY + 80),
    };
  }

  ctx.restore();
  return hitBox;
}

/**
 * Draw standalone face age/gender cards when faces are detected without a matched body pose.
 */
export function drawStandaloneFaceOverlays(ctx, faces, width, height, mirror, transform, formatAgeRangeFn) {
  if (!Array.isArray(faces) || !faces.length) return;
  ctx.save();

  for (const face of faces) {
    const b = face.box;
    const bxRaw = transform.offsetX + b.x * transform.drawW;
    const bw = b.w * transform.drawW;
    const bh = b.h * transform.drawH;
    const bx = mirror ? width - bxRaw - bw : bxRaw;
    const by = transform.offsetY + b.y * transform.drawH;
    const isFemale = face.gender === 'female';
    const accent = isFemale ? '#f472b6' : '#38bdf8';

    ctx.strokeStyle = accent;
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.roundRect(bx, by, bw, bh, 8);
    ctx.stroke();

    const ageStr = formatAgeRangeFn(face.age) || 'Age --';
    const genderStr = isFemale ? 'Female' : 'Male';
    const conf = Math.round((face.genderProbability || 0.8) * 100);
    const label = `${genderStr} (${conf}%) · ${ageStr}`;

    ctx.font = '600 11.5px "Inter", system-ui, sans-serif';
    const tw = ctx.measureText(label).width;
    const pw = tw + 16;
    const ph = 24;
    const px = Math.max(10, Math.min(width - pw - 10, bx + bw / 2 - pw / 2));
    const py = Math.max(54, by - ph - 8);

    ctx.fillStyle = 'rgba(11, 15, 23, 0.86)';
    ctx.strokeStyle = accent;
    ctx.lineWidth = 1.4;
    ctx.beginPath();
    ctx.roundRect(px, py, pw, ph, 8);
    ctx.fill();
    ctx.stroke();

    ctx.fillStyle = isFemale ? '#fbcfe8' : '#bae6fd';
    ctx.fillText(label, px + 8, py + 16);
  }

  ctx.restore();
}

/**
 * Helper to synthesize one stylized person + 33 normalized landmarks for Interactive Demo Mode.
 */
function buildSyntheticPerson(ctx, width, height, viewMode, poseType, timeSec, cx, scale, phaseOffset) {
  const breath = Math.sin(timeSec * 2.1 + phaseOffset) * 0.005 * scale;
  const lm = Array.from({ length: 33 }, () => ({ x: cx, y: 0.5, z: 0, visibility: 0.05 }));
  const setLm = (idx, x, y, v = 0.99) => {
    lm[idx] = { x, y, z: 0, visibility: v };
  };

  if (viewMode === 'front') {
    let headDrop = 0;
    let shoulderTilt = 0;
    let headTilt = 0;
    let scaleBoost = 0;

    if (poseType === 'slouch') {
      headDrop = 0.082 * scale;
      scaleBoost = 0.03 * scale;
    } else if (poseType === 'tilt') {
      shoulderTilt = 0.044 * scale;
      headTilt = 0.026 * scale;
      headDrop = 0.018 * scale;
    }

    const shW = 0.135 * scale + scaleBoost;
    const shY = 0.6 + breath;

    setLm(11, cx + shW, shY + shoulderTilt);
    setLm(12, cx - shW, shY - shoulderTilt);
    setLm(13, cx + shW + 0.035 * scale, shY + 0.2 * scale);
    setLm(14, cx - shW - 0.035 * scale, shY + 0.2 * scale);
    setLm(15, cx + shW + 0.01 * scale, shY + 0.34 * scale);
    setLm(16, cx - shW - 0.01 * scale, shY + 0.34 * scale);
    setLm(23, cx + shW * 0.72, 0.95);
    setLm(24, cx - shW * 0.72, 0.95);

    const headY = shY - 0.24 * scale + headDrop;
    const headX = cx + (poseType === 'tilt' ? 0.018 * scale : 0);
    setLm(0, headX, headY + 0.016 * scale);
    setLm(2, headX + 0.024 * scale, headY - 0.008 * scale + headTilt * 0.45);
    setLm(5, headX - 0.024 * scale, headY - 0.008 * scale - headTilt * 0.45);
    setLm(7, headX + 0.05 * scale, headY + headTilt);
    setLm(8, headX - 0.05 * scale, headY - headTilt);

    ctx.save();
    ctx.fillStyle = 'rgba(148, 163, 184, 0.12)';
    ctx.strokeStyle = 'rgba(148, 163, 184, 0.25)';
    ctx.lineWidth = 1.8;

    ctx.beginPath();
    ctx.moveTo(lm[12].x * width, lm[12].y * height);
    ctx.lineTo(lm[11].x * width, lm[11].y * height);
    ctx.lineTo(lm[23].x * width, height);
    ctx.lineTo(lm[24].x * width, height);
    ctx.closePath();
    ctx.fill();
    ctx.stroke();

    ctx.beginPath();
    ctx.ellipse(headX * width, headY * height, width * 0.044 * scale, height * 0.096 * scale, headTilt * 4, 0, Math.PI * 2);
    ctx.fill();
    ctx.stroke();
    ctx.restore();
  } else {
    let forwardShift = 0.01 * scale;
    let torsoLean = 0.015 * scale;
    let headDrop = 0;

    if (poseType === 'slouch') {
      forwardShift = 0.095 * scale;
      torsoLean = 0.055 * scale;
      headDrop = 0.038 * scale;
    } else if (poseType === 'tilt') {
      forwardShift = 0.052 * scale;
      torsoLean = 0.028 * scale;
      headDrop = 0.018 * scale;
    }

    const hipX = cx - 0.03 * scale;
    const hipY = 0.9;
    const shX = hipX + torsoLean;
    const shY = 0.58 + breath;
    const earX = shX + forwardShift;
    const earY = shY - 0.24 * scale + headDrop;

    setLm(8, earX, earY, 0.99);
    setLm(12, shX, shY, 0.99);
    setLm(14, shX + 0.02 * scale, shY + 0.19 * scale, 0.95);
    setLm(16, shX + 0.1 * scale, shY + 0.22 * scale, 0.92);
    setLm(24, hipX, hipY, 0.98);
    setLm(0, earX + 0.068 * scale, earY + (poseType === 'slouch' ? 0.035 : 0.01) * scale, 0.99);
    setLm(5, earX + 0.04 * scale, earY - 0.01 * scale, 0.95);

    ctx.save();
    ctx.fillStyle = 'rgba(148, 163, 184, 0.12)';
    ctx.strokeStyle = 'rgba(148, 163, 184, 0.25)';
    ctx.lineWidth = 1.8;

    ctx.beginPath();
    ctx.ellipse(earX * width + 10 * scale, earY * height, width * 0.044 * scale, height * 0.09 * scale, 0.08, 0, Math.PI * 2);
    ctx.fill();
    ctx.stroke();

    ctx.beginPath();
    ctx.moveTo((shX - 0.04 * scale) * width, shY * height);
    ctx.lineTo((shX + 0.04 * scale) * width, shY * height);
    ctx.lineTo((hipX + 0.05 * scale) * width, height);
    ctx.lineTo((hipX - 0.05 * scale) * width, height);
    ctx.closePath();
    ctx.fill();
    ctx.stroke();
    ctx.restore();
  }

  return lm;
}

/**
 * Render studio backdrop + 1 or 3 simulated people for Interactive Demo Mode.
 * Returns array of [{ trackId, landmarks, confidence }].
 */
export function renderDemoSceneAndLandmarks(ctx, width, height, viewMode, demoPose, timeSec) {
  const grad = ctx.createRadialGradient(width * 0.5, height * 0.42, 40, width * 0.5, height * 0.5, width * 0.72);
  grad.addColorStop(0, '#172235');
  grad.addColorStop(1, '#080c14');
  ctx.fillStyle = grad;
  ctx.fillRect(0, 0, width, height);

  ctx.strokeStyle = 'rgba(255, 255, 255, 0.035)';
  ctx.lineWidth = 1;
  const gridStep = 44;
  for (let x = 0; x < width; x += gridStep) {
    ctx.beginPath();
    ctx.moveTo(x, 0);
    ctx.lineTo(x, height);
    ctx.stroke();
  }
  for (let y = 0; y < height; y += gridStep) {
    ctx.beginPath();
    ctx.moveTo(0, y);
    ctx.lineTo(width, y);
    ctx.stroke();
  }

  const people = [];

  if (demoPose === 'group') {
    const configs = [
      {
        id: 1,
        cx: 0.22,
        pose: 'good',
        scale: 0.76,
        phase: 0,
        demographics: { rawAge: 26, ageRange: '23–29 yrs', gender: 'female', genderLabel: 'Female', genderConfidence: 94 },
      },
      {
        id: 2,
        cx: 0.5,
        pose: 'slouch',
        scale: 0.82,
        phase: 1.7,
        demographics: { rawAge: 32, ageRange: '29–35 yrs', gender: 'male', genderLabel: 'Male', genderConfidence: 96 },
      },
      {
        id: 3,
        cx: 0.78,
        pose: 'tilt',
        scale: 0.76,
        phase: 3.1,
        demographics: { rawAge: 38, ageRange: '35–41 yrs', gender: 'female', genderLabel: 'Female', genderConfidence: 91 },
      },
    ];
    for (const cfg of configs) {
      const lm = buildSyntheticPerson(ctx, width, height, viewMode, cfg.pose, timeSec, cfg.cx, cfg.scale, cfg.phase);
      people.push({ trackId: cfg.id, landmarks: lm, confidence: 98, demographics: cfg.demographics });
    }
  } else {
    let activePose = demoPose;
    if (demoPose === 'auto') {
      const cycle = timeSec % 15;
      if (cycle < 5) activePose = 'good';
      else if (cycle < 10) activePose = 'slouch';
      else activePose = 'tilt';
    }
    const lm = buildSyntheticPerson(ctx, width, height, viewMode, activePose, timeSec, 0.5, 1.0, 0);
    people.push({
      trackId: 1,
      landmarks: lm,
      confidence: 99,
      demographics: { rawAge: 28, ageRange: '25–31 yrs', gender: 'male', genderLabel: 'Male', genderConfidence: 95 },
    });
  }

  ctx.save();
  ctx.font = '600 11px "Inter", sans-serif';
  ctx.fillStyle = 'rgba(148, 163, 184, 0.55)';
  ctx.fillText(
    demoPose === 'group' ? 'INTERACTIVE MULTI-PERSON DEMO (CLICK ANY PERSON TO INSPECT)' : 'INTERACTIVE DEMO SIMULATION',
    16,
    height - 76
  );
  ctx.restore();

  return people;
}

/**
 * Draw the live posture score sparkline chart.
 */
export function drawHistoryChart(canvas, samples) {
  const rect = canvas.getBoundingClientRect();
  const dpr = window.devicePixelRatio || 1;
  const w = Math.max(100, Math.floor(rect.width));
  const h = Math.max(60, Math.floor(rect.height));

  if (canvas.width !== w * dpr || canvas.height !== h * dpr) {
    canvas.width = w * dpr;
    canvas.height = h * dpr;
  }

  const ctx = canvas.getContext('2d');
  ctx.save();
  ctx.scale(dpr, dpr);
  ctx.clearRect(0, 0, w, h);

  if (!samples || samples.length < 2) {
    ctx.restore();
    return;
  }

  const padY = 10;
  const plotH = h - padY * 2;

  const goodLineY = padY + plotH * (1 - 0.8);
  ctx.strokeStyle = 'rgba(16, 185, 129, 0.2)';
  ctx.setLineDash([4, 4]);
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(0, goodLineY);
  ctx.lineTo(w, goodLineY);
  ctx.stroke();
  ctx.setLineDash([]);

  const stepX = w / Math.max(1, samples.length - 1);

  const fillGrad = ctx.createLinearGradient(0, 0, 0, h);
  fillGrad.addColorStop(0, 'rgba(56, 189, 248, 0.22)');
  fillGrad.addColorStop(1, 'rgba(56, 189, 248, 0.0)');

  ctx.beginPath();
  samples.forEach((s, idx) => {
    const x = idx * stepX;
    const y = padY + plotH * (1 - s.score / 100);
    if (idx === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  });
  ctx.lineTo(w, h);
  ctx.lineTo(0, h);
  ctx.closePath();
  ctx.fillStyle = fillGrad;
  ctx.fill();

  ctx.lineWidth = 2.2;
  ctx.lineCap = 'round';
  ctx.lineJoin = 'round';

  for (let i = 1; i < samples.length; i++) {
    const prev = samples[i - 1];
    const curr = samples[i];
    const x1 = (i - 1) * stepX;
    const y1 = padY + plotH * (1 - prev.score / 100);
    const x2 = i * stepX;
    const y2 = padY + plotH * (1 - curr.score / 100);

    ctx.strokeStyle = STATE_COLORS[curr.status] || STATE_COLORS.neutral;
    ctx.beginPath();
    ctx.moveTo(x1, y1);
    ctx.lineTo(x2, y2);
    ctx.stroke();
  }

  ctx.restore();
}
