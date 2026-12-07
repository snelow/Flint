(() => {
  const layer = document.getElementById('bgEffectLayer');
  if (!layer) return;

  const glowCanvas = document.createElement('canvas');
  glowCanvas.id = 'bgGlowCanvas';
  glowCanvas.className = 'bg-glow-canvas';
  layer.appendChild(glowCanvas);
  const glowCtx = glowCanvas.getContext('2d');

  const canvas = document.createElement('canvas');
  canvas.id = 'bgAnimCanvas';
  canvas.className = 'bg-anim-canvas';
  layer.appendChild(canvas);

  const fluidCanvas = document.createElement('canvas');
  fluidCanvas.id = 'bgFluidCanvas';
  fluidCanvas.className = 'bg-anim-canvas';
  fluidCanvas.style.display = 'none';
  layer.appendChild(fluidCanvas);

  const ctx = canvas.getContext('2d');
  if (!ctx) return;

  let width = 0;
  let height = 0;
  let dpr = 1;
  let rafId = 0;
  let lastFrameMs = 0;
  let mode = document.documentElement.dataset.bgAnimation || 'none';
  let mouseX = -9999;
  let mouseY = -9999;
  let mouseActive = false;
  let ripples = [];

  let palette = {
    accentRgb: { r: 255, g: 85, b: 0 },
    bgRgb: { r: 245, g: 243, b: 239 },
    inkRgb: { r: 236, g: 238, b: 242 },
    isLight: false
  };

  let nodes = [];
  let flowParticles = [];
  let kvBlocks = [];
  let kvCols = 0;
  let kvRows = 0;
  let tokenTracks = [];
  let fluidEngine = null;
  let lastMoveTime = 0;
  let prevMouseX = -9999;
  let prevMouseY = -9999;

  // Live inference telemetry state (updated via 'flint:inference' events)
  let inferenceActive = false;
  let kvPos = 0;
  let displayKvPos = 0;
  let kvMax = 50000;
  let tokenPulse = 0;
  let liveTps = 0;
  let displayTps = 0;
  let peakTps = 0;
  const TPS_HIST_LEN = 120;
  const tpsHistory = new Float32Array(TPS_HIST_LEN);
  let tpsSampleAccum = 0;
  let radarWave = 0;

  function parseHexRgb(hex) {
    const m = String(hex || '').trim().match(/^#?([0-9a-fA-F]{6})$/);
    if (!m) return null;
    const n = parseInt(m[1], 16);
    return { r: (n >> 16) & 255, g: (n >> 8) & 255, b: n & 255 };
  }

  function refreshPalette() {
    const style = getComputedStyle(document.documentElement);
    const ac = parseHexRgb(style.getPropertyValue('--accent'));
    const bg = parseHexRgb(style.getPropertyValue('--bg'));
    const text = parseHexRgb(style.getPropertyValue('--text'));
    if (ac) palette.accentRgb = ac;
    if (text) palette.inkRgb = text;
    if (bg) {
      palette.bgRgb = bg;
      const lum = (0.2126 * bg.r + 0.7152 * bg.g + 0.0722 * bg.b) / 255;
      palette.isLight = lum > 0.45;
    }
  }

  function renderDitheredGlow() {
    if (!glowCtx || width <= 0 || height <= 0) return;
    const w = Math.max(1, Math.floor(width));
    const h = Math.max(1, Math.floor(height));
    glowCanvas.width = w;
    glowCanvas.height = h;

    const img = glowCtx.createImageData(w, h);
    const data = img.data;
    const { bgRgb, accentRgb, isLight } = palette;
    const peakAlpha = isLight ? 0.048 : 0.055;
    const cx = w * 0.5;
    const cy = h * 0.44;
    const invRx = 1 / Math.max(1, Math.hypot(cx, cy));

    let seed = 0x13579bdf;
    let p = 0;

    for (let y = 0; y < h; y++) {
      const dy = y - cy;
      const dy2 = dy * dy;
      for (let x = 0; x < w; x++) {
        const dx = x - cx;
        const t = Math.min(1, Math.sqrt(dx * dx + dy2) * invRx);
        // Smoothstep-squared falloff (zero gradient slope at both center and edges)
        const u = 1 - t;
        const falloff = u * u * (3 - 2 * u);
        const a = peakAlpha * falloff * falloff;

        // Triangular dither in [-1, 1] LSB to eliminate 8-bit contour rings
        seed ^= seed << 13;
        seed ^= seed >>> 17;
        seed ^= seed << 5;
        const r1 = (seed & 0xffff) / 65536;
        const r2 = ((seed >>> 16) & 0xffff) / 65536;
        const dither = (r1 - r2) * 1.15;

        data[p]     = bgRgb.r + (accentRgb.r - bgRgb.r) * a + dither;
        data[p + 1] = bgRgb.g + (accentRgb.g - bgRgb.g) * a + dither;
        data[p + 2] = bgRgb.b + (accentRgb.b - bgRgb.b) * a + dither;
        data[p + 3] = 255;
        p += 4;
      }
    }
    glowCtx.putImageData(img, 0, 0);
  }

  function initConstellation() {
    const count = Math.max(68, Math.min(135, Math.floor((width * height) / 11500)));
    nodes = Array.from({ length: count }, () => ({
      x: Math.random() * width,
      y: Math.random() * height,
      vx: (Math.random() - 0.5) * 24,
      vy: (Math.random() - 0.5) * 24,
      r: 1.1 + Math.random() * 1.7,
      accent: Math.random() < 0.30
    }));
  }

  function spawnFlowParticle(randomPos = true, staggerLife = false) {
    const maxLife = 4.5 + Math.random() * 6.5;
    return {
      x: randomPos ? Math.random() * width : (Math.random() < 0.5 ? 0 : Math.random() * width),
      y: randomPos ? Math.random() * height : (Math.random() < 0.5 ? Math.random() * height : 0),
      px: 0,
      py: 0,
      life: staggerLife ? Math.random() * maxLife * 0.8 : 0,
      maxLife,
      speed: 42 + Math.random() * 36,
      accent: Math.random() < 0.38
    };
  }

  function initFlowField() {
    const count = Math.max(140, Math.min(280, Math.floor((width * height) / 6800)));
    flowParticles = Array.from({ length: count }, () => {
      const p = spawnFlowParticle(true, true);
      p.px = p.x;
      p.py = p.y;
      return p;
    });
  }

  function initKvMatrix() {
    const step = 22;
    kvCols = Math.max(1, Math.ceil(width / step));
    kvRows = Math.max(1, Math.ceil(height / step));
    const total = kvCols * kvRows;
    kvBlocks = new Float32Array(total);
    for (let i = 0; i < total; i++) {
      kvBlocks[i] = Math.random();
    }
  }

  function initTokenStream() {
    const count = Math.max(22, Math.min(44, Math.floor(width / 42)));
    tokenTracks = Array.from({ length: count }, (_, idx) => ({
      x: ((idx + 0.5) / count) * width + (Math.random() - 0.5) * 14,
      y: Math.random() * height,
      speed: 24 + Math.random() * 34,
      segs: 5 + Math.floor(Math.random() * 6),
      accent: Math.random() < 0.25,
      spark: 0
    }));
  }

  function resize() {
    dpr = Math.min(window.devicePixelRatio || 1, 2);
    width = window.innerWidth;
    height = window.innerHeight;
    canvas.width = Math.max(1, Math.floor(width * dpr));
    canvas.height = Math.max(1, Math.floor(height * dpr));
    canvas.style.width = `${width}px`;
    canvas.style.height = `${height}px`;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    fluidCanvas.width = Math.max(1, Math.floor(width * 0.5));
    fluidCanvas.height = Math.max(1, Math.floor(height * 0.5));
    fluidCanvas.style.width = `${width}px`;
    fluidCanvas.style.height = `${height}px`;
    renderDitheredGlow();
    initConstellation();
    initFlowField();
    initKvMatrix();
    initTokenStream();
    if (fluidEngine) fluidEngine.resize();
  }

  function drawConstellation(dt) {
    ctx.clearRect(0, 0, width, height);
    const { accentRgb, inkRgb, isLight } = palette;
    const linkDist = 175;
    const linkDistSq = linkDist * linkDist;
    const mouseDist = 230;
    const mouseDistSq = mouseDist * mouseDist;
    const baseLineAlpha = isLight ? 0.22 : 0.20;
    const baseDotAlpha = isLight ? 0.48 : 0.45;

    for (let i = 0; i < nodes.length; i++) {
      const n = nodes[i];
      if (mouseActive) {
        const dx = mouseX - n.x;
        const dy = mouseY - n.y;
        const dSq = dx * dx + dy * dy;
        if (dSq < mouseDistSq && dSq > 4) {
          const d = Math.sqrt(dSq);
          const pull = (1 - d / mouseDist) * 14 * dt;
          n.vx += (dx / d) * pull;
          n.vy += (dy / d) * pull;
        }
      }

      // Apply click ripples gently pushing nodes outward
      for (let r = 0; r < ripples.length; r++) {
        const rp = ripples[r];
        const dx = n.x - rp.x;
        const dy = n.y - rp.y;
        const d = Math.sqrt(dx * dx + dy * dy);
        if (Math.abs(d - rp.radius) < 38 && d > 1) {
          const push = rp.strength * 42 * dt;
          n.vx += (dx / d) * push;
          n.vy += (dy / d) * push;
        }
      }

      n.vx *= 0.992;
      n.vy *= 0.992;
      const speed = Math.hypot(n.vx, n.vy);
      if (speed > 36) {
        n.vx = (n.vx / speed) * 36;
        n.vy = (n.vy / speed) * 36;
      } else if (speed < 8) {
        n.vx += (Math.random() - 0.5) * 1.2;
        n.vy += (Math.random() - 0.5) * 1.2;
      }

      n.x += n.vx * dt;
      n.y += n.vy * dt;

      if (n.x < -20) n.x = width + 20;
      if (n.x > width + 20) n.x = -20;
      if (n.y < -20) n.y = height + 20;
      if (n.y > height + 20) n.y = -20;
    }

    ctx.lineWidth = 1;
    for (let i = 0; i < nodes.length; i++) {
      const a = nodes[i];
      for (let j = i + 1; j < nodes.length; j++) {
        const b = nodes[j];
        const dx = a.x - b.x;
        const dy = a.y - b.y;
        const dSq = dx * dx + dy * dy;
        if (dSq < linkDistSq) {
          const t = 1 - Math.sqrt(dSq) / linkDist;
          const rgb = (a.accent || b.accent) ? accentRgb : inkRgb;
          ctx.strokeStyle = `rgba(${rgb.r}, ${rgb.g}, ${rgb.b}, ${(baseLineAlpha * t).toFixed(3)})`;
          ctx.beginPath();
          ctx.moveTo(a.x, a.y);
          ctx.lineTo(b.x, b.y);
          ctx.stroke();
        }
      }

      if (mouseActive) {
        const mdx = a.x - mouseX;
        const mdy = a.y - mouseY;
        const mdSq = mdx * mdx + mdy * mdy;
        if (mdSq < mouseDistSq) {
          const t = 1 - Math.sqrt(mdSq) / mouseDist;
          ctx.strokeStyle = `rgba(${accentRgb.r}, ${accentRgb.g}, ${accentRgb.b}, ${(0.42 * t).toFixed(3)})`;
          ctx.beginPath();
          ctx.moveTo(a.x, a.y);
          ctx.lineTo(mouseX, mouseY);
          ctx.stroke();
        }
      }

      const rgb = a.accent ? accentRgb : inkRgb;
      ctx.fillStyle = `rgba(${rgb.r}, ${rgb.g}, ${rgb.b}, ${baseDotAlpha})`;
      ctx.beginPath();
      ctx.arc(a.x, a.y, a.r, 0, Math.PI * 2);
      ctx.fill();
    }
  }

  function drawFlowField(dt, t) {
    const { accentRgb, inkRgb, isLight } = palette;
    ctx.fillStyle = isLight ? 'rgba(245, 243, 239, 0.055)' : 'rgba(13, 14, 17, 0.055)';
    ctx.globalCompositeOperation = 'destination-out';
    ctx.fillRect(0, 0, width, height);
    ctx.globalCompositeOperation = 'source-over';

    ctx.lineWidth = 1.65;
    ctx.lineCap = 'round';

    for (let i = 0; i < flowParticles.length; i++) {
      const p = flowParticles[i];
      p.px = p.x;
      p.py = p.y;
      p.life += dt;

      const nx = p.x * 0.0032;
      const ny = p.y * 0.0032;
      let angle = Math.sin(nx + t * 0.18) * Math.PI + Math.cos(ny - t * 0.14) * Math.PI;

      if (mouseActive) {
        const dx = p.x - mouseX;
        const dy = p.y - mouseY;
        const d = Math.sqrt(dx * dx + dy * dy);
        if (d < 160 && d > 2) {
          const swirl = Math.atan2(dy, dx) + Math.PI * 0.5;
          const blend = 1 - d / 160;
          angle = angle * (1 - blend * 0.65) + swirl * (blend * 0.65);
        }
      }

      p.x += Math.cos(angle) * p.speed * dt;
      p.y += Math.sin(angle) * p.speed * dt;

      if (p.life > p.maxLife || p.x < -10 || p.x > width + 10 || p.y < -10 || p.y > height + 10) {
        const np = spawnFlowParticle(true);
        np.px = np.x;
        np.py = np.y;
        flowParticles[i] = np;
        continue;
      }

      const fade = Math.sin((p.life / p.maxLife) * Math.PI);
      const alpha = (isLight ? 0.22 : 0.20) * fade;
      const rgb = p.accent ? accentRgb : inkRgb;
      ctx.strokeStyle = `rgba(${rgb.r}, ${rgb.g}, ${rgb.b}, ${alpha.toFixed(3)})`;
      ctx.beginPath();
      ctx.moveTo(p.px, p.py);
      ctx.lineTo(p.x, p.y);
      ctx.stroke();
    }
  }

  function createFluidEngine(glCanvas) {
    const gl = glCanvas.getContext('webgl2', {
      alpha: true,
      depth: false,
      stencil: false,
      antialias: false,
      powerPreference: 'low-power',
      premultipliedAlpha: true,
      preserveDrawingBuffer: false
    });
    if (!gl) return null;

    const extFloat = gl.getExtension('EXT_color_buffer_float');
    const extHalf = gl.getExtension('EXT_color_buffer_half_float');
    gl.getExtension('OES_texture_float_linear');
    if (!extFloat && !extHalf) return null;

    const internalFormat = gl.RGBA16F;
    const texType = gl.HALF_FLOAT;

    const baseVert = `#version 300 es
      precision highp float;
      in vec2 aPosition;
      out vec2 vUv;
      out vec2 vL;
      out vec2 vR;
      out vec2 vT;
      out vec2 vB;
      uniform vec2 texelSize;
      void main() {
        vUv = aPosition * 0.5 + 0.5;
        vL = vUv - vec2(texelSize.x, 0.0);
        vR = vUv + vec2(texelSize.x, 0.0);
        vT = vUv + vec2(0.0, texelSize.y);
        vB = vUv - vec2(0.0, texelSize.y);
        gl_Position = vec4(aPosition, 0.0, 1.0);
      }
    `;

    const splatFrag = `#version 300 es
      precision highp float;
      in vec2 vUv;
      out vec4 fragColor;
      uniform sampler2D uTarget;
      uniform float aspectRatio;
      uniform vec3 color;
      uniform vec2 point;
      uniform float radius;
      void main() {
        vec2 p = vUv - point;
        p.x *= aspectRatio;
        vec3 splat = exp(-dot(p, p) / radius) * color;
        vec3 base = texture(uTarget, vUv).xyz;
        fragColor = vec4(base + splat, 1.0);
      }
    `;

    const advectionFrag = `#version 300 es
      precision highp float;
      in vec2 vUv;
      out vec4 fragColor;
      uniform sampler2D uVelocity;
      uniform sampler2D uSource;
      uniform vec2 texelSize;
      uniform float dt;
      uniform float dissipation;
      void main() {
        vec2 coord = vUv - dt * texture(uVelocity, vUv).xy * texelSize;
        vec4 result = texture(uSource, coord);
        fragColor = result * dissipation;
      }
    `;

    const divergenceFrag = `#version 300 es
      precision highp float;
      in vec2 vUv;
      in vec2 vL;
      in vec2 vR;
      in vec2 vT;
      in vec2 vB;
      out vec4 fragColor;
      uniform sampler2D uVelocity;
      void main() {
        float L = texture(uVelocity, vL).x;
        float R = texture(uVelocity, vR).x;
        float T = texture(uVelocity, vT).y;
        float B = texture(uVelocity, vB).y;
        vec2 C = texture(uVelocity, vUv).xy;
        if (vL.x < 0.0) L = -C.x;
        if (vR.x > 1.0) R = -C.x;
        if (vT.y > 1.0) T = -C.y;
        if (vB.y < 0.0) B = -C.y;
        float div = 0.5 * (R - L + T - B);
        fragColor = vec4(div, 0.0, 0.0, 1.0);
      }
    `;

    const curlFrag = `#version 300 es
      precision highp float;
      in vec2 vL;
      in vec2 vR;
      in vec2 vT;
      in vec2 vB;
      out vec4 fragColor;
      uniform sampler2D uVelocity;
      void main() {
        float L = texture(uVelocity, vL).y;
        float R = texture(uVelocity, vR).y;
        float T = texture(uVelocity, vT).x;
        float B = texture(uVelocity, vB).x;
        float vorticity = R - L - T + B;
        fragColor = vec4(0.5 * vorticity, 0.0, 0.0, 1.0);
      }
    `;

    const vorticityFrag = `#version 300 es
      precision highp float;
      in vec2 vUv;
      in vec2 vL;
      in vec2 vR;
      in vec2 vT;
      in vec2 vB;
      out vec4 fragColor;
      uniform sampler2D uVelocity;
      uniform sampler2D uCurl;
      uniform float curl;
      uniform float dt;
      void main() {
        float L = texture(uCurl, vL).x;
        float R = texture(uCurl, vR).x;
        float T = texture(uCurl, vT).x;
        float B = texture(uCurl, vB).x;
        float C = texture(uCurl, vUv).x;
        vec2 force = 0.5 * vec2(abs(T) - abs(B), abs(R) - abs(L));
        force /= length(force) + 0.0001;
        force *= curl * C;
        force.y *= -1.0;
        vec2 vel = texture(uVelocity, vUv).xy + force * dt;
        vel = clamp(vel, -1000.0, 1000.0);
        fragColor = vec4(vel, 0.0, 1.0);
      }
    `;

    const pressureFrag = `#version 300 es
      precision highp float;
      in vec2 vUv;
      in vec2 vL;
      in vec2 vR;
      in vec2 vT;
      in vec2 vB;
      out vec4 fragColor;
      uniform sampler2D uPressure;
      uniform sampler2D uDivergence;
      void main() {
        float L = texture(uPressure, vL).x;
        float R = texture(uPressure, vR).x;
        float T = texture(uPressure, vT).x;
        float B = texture(uPressure, vB).x;
        float div = texture(uDivergence, vUv).x;
        float pressure = (L + R + B + T - div) * 0.25;
        fragColor = vec4(pressure, 0.0, 0.0, 1.0);
      }
    `;

    const gradientSubtractFrag = `#version 300 es
      precision highp float;
      in vec2 vUv;
      in vec2 vL;
      in vec2 vR;
      in vec2 vT;
      in vec2 vB;
      out vec4 fragColor;
      uniform sampler2D uPressure;
      uniform sampler2D uVelocity;
      void main() {
        float L = texture(uPressure, vL).x;
        float R = texture(uPressure, vR).x;
        float T = texture(uPressure, vT).x;
        float B = texture(uPressure, vB).x;
        vec2 vel = texture(uVelocity, vUv).xy - vec2(R - L, T - B);
        fragColor = vec4(vel, 0.0, 1.0);
      }
    `;

    const clearFrag = `#version 300 es
      precision highp float;
      in vec2 vUv;
      out vec4 fragColor;
      uniform sampler2D uTexture;
      uniform float value;
      void main() {
        fragColor = value * texture(uTexture, vUv);
      }
    `;

    const displayFrag = `#version 300 es
      precision highp float;
      in vec2 vUv;
      out vec4 fragColor;
      uniform sampler2D uTexture;
      uniform float uMaxAlpha;
      uniform float uAlphaGain;
      void main() {
        vec3 c = max(vec3(0.0), texture(uTexture, vUv).rgb);
        float lum = max(c.r, max(c.g, c.b));
        float alpha = clamp(lum * uAlphaGain, 0.0, uMaxAlpha);
        // Subtle triangular dither in 8-bit output to keep faint trails band-free
        float n1 = fract(sin(dot(gl_FragCoord.xy, vec2(12.9898, 78.233))) * 43758.5453);
        float n2 = fract(sin(dot(gl_FragCoord.xy + vec2(1.7, 3.1), vec2(39.346, 11.135))) * 43758.5453);
        float dither = (n1 - n2) * (1.0 / 255.0);
        vec3 outColor = clamp((c / max(lum, 0.0001)) * alpha + dither * step(0.002, alpha), 0.0, 1.0);
        fragColor = vec4(outColor, clamp(alpha + dither * step(0.002, alpha), 0.0, uMaxAlpha));
      }
    `;

    function compile(type, src) {
      const sh = gl.createShader(type);
      gl.shaderSource(sh, src);
      gl.compileShader(sh);
      return sh;
    }

    function createProgram(vertSrc, fragSrc) {
      const prog = gl.createProgram();
      gl.attachShader(prog, compile(gl.VERTEX_SHADER, vertSrc));
      gl.attachShader(prog, compile(gl.FRAGMENT_SHADER, fragSrc));
      gl.linkProgram(prog);
      const uniforms = {};
      const count = gl.getProgramParameter(prog, gl.ACTIVE_UNIFORMS);
      for (let i = 0; i < count; i++) {
        const name = gl.getActiveUniform(prog, i).name;
        uniforms[name] = gl.getUniformLocation(prog, name);
      }
      return { prog, uniforms, use() { gl.useProgram(prog); } };
    }

    const splatProg = createProgram(baseVert, splatFrag);
    const advectionProg = createProgram(baseVert, advectionFrag);
    const divergenceProg = createProgram(baseVert, divergenceFrag);
    const curlProg = createProgram(baseVert, curlFrag);
    const vorticityProg = createProgram(baseVert, vorticityFrag);
    const pressureProg = createProgram(baseVert, pressureFrag);
    const gradSubProg = createProgram(baseVert, gradientSubtractFrag);
    const clearProg = createProgram(baseVert, clearFrag);
    const displayProg = createProgram(baseVert, displayFrag);

    const quadVbo = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, quadVbo);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, -1, 1, 1, 1, 1, -1]), gl.STATIC_DRAW);
    const quadEbo = gl.createBuffer();
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, quadEbo);
    gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, new Uint16Array([0, 1, 2, 0, 2, 3]), gl.STATIC_DRAW);
    gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);
    gl.enableVertexAttribArray(0);

    function blit(target) {
      if (!target) {
        gl.viewport(0, 0, gl.drawingBufferWidth, gl.drawingBufferHeight);
        gl.bindFramebuffer(gl.FRAMEBUFFER, null);
      } else {
        gl.viewport(0, 0, target.width, target.height);
        gl.bindFramebuffer(gl.FRAMEBUFFER, target.fbo);
      }
      gl.drawElements(gl.TRIANGLES, 6, gl.UNSIGNED_SHORT, 0);
    }

    function createFBO(w, h, filter) {
      const tex = gl.createTexture();
      gl.bindTexture(gl.TEXTURE_2D, tex);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, filter);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, filter);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
      gl.texImage2D(gl.TEXTURE_2D, 0, internalFormat, w, h, 0, gl.RGBA, texType, null);
      const fbo = gl.createFramebuffer();
      gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
      gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, tex, 0);
      gl.viewport(0, 0, w, h);
      gl.clearColor(0, 0, 0, 0);
      gl.clear(gl.COLOR_BUFFER_BIT);
      return {
        tex, fbo, width: w, height: h, texelSizeX: 1 / w, texelSizeY: 1 / h,
        attach(unit) {
          gl.activeTexture(gl.TEXTURE0 + unit);
          gl.bindTexture(gl.TEXTURE_2D, tex);
          return unit;
        }
      };
    }

    function createDoubleFBO(w, h, filter) {
      let a = createFBO(w, h, filter);
      let b = createFBO(w, h, filter);
      return {
        width: w, height: h, texelSizeX: a.texelSizeX, texelSizeY: a.texelSizeY,
        get read() { return a; },
        get write() { return b; },
        swap() { const tmp = a; a = b; b = tmp; }
      };
    }

    function getResolution(base) {
      const aspect = glCanvas.width / Math.max(1, glCanvas.height);
      return aspect >= 1
        ? { width: Math.round(base * aspect), height: base }
        : { width: base, height: Math.round(base / aspect) };
    }

    let simRes = getResolution(96);
    let dyeRes = getResolution(320);
    let velocity = createDoubleFBO(simRes.width, simRes.height, gl.LINEAR);
    let dye = createDoubleFBO(dyeRes.width, dyeRes.height, gl.LINEAR);
    let divergence = createFBO(simRes.width, simRes.height, gl.NEAREST);
    let curl = createFBO(simRes.width, simRes.height, gl.NEAREST);
    let pressure = createDoubleFBO(simRes.width, simRes.height, gl.NEAREST);

    let lastIdleSplat = 0;

    function splat(xNorm, yNorm, dx, dy, colorRgb) {
      const aspect = glCanvas.width / Math.max(1, glCanvas.height);
      splatProg.use();
      gl.uniform1i(splatProg.uniforms.uTarget, velocity.read.attach(0));
      gl.uniform1f(splatProg.uniforms.aspectRatio, aspect);
      gl.uniform2f(splatProg.uniforms.point, xNorm, yNorm);
      gl.uniform3f(splatProg.uniforms.color, dx, dy, 0);
      gl.uniform1f(splatProg.uniforms.radius, 0.00055);
      blit(velocity.write);
      velocity.swap();

      gl.uniform1i(splatProg.uniforms.uTarget, dye.read.attach(0));
      gl.uniform3f(splatProg.uniforms.color, colorRgb[0], colorRgb[1], colorRgb[2]);
      gl.uniform1f(splatProg.uniforms.radius, 0.00065);
      blit(dye.write);
      dye.swap();
    }

    function themeDyeColor(blendFactor = 0.0) {
      const { accentRgb, inkRgb } = palette;
      const ar = accentRgb.r / 255;
      const ag = accentRgb.g / 255;
      const ab = accentRgb.b / 255;
      const ir = inkRgb.r / 255;
      const ig = inkRgb.g / 255;
      const ib = inkRgb.b / 255;
      const k = 0.25 + blendFactor * 0.45;
      return [
        ar * (1 - k) + ir * k,
        ag * (1 - k) + ig * k,
        ab * (1 - k) + ib * k
      ];
    }

    function resizeEngine() {
      simRes = getResolution(96);
      dyeRes = getResolution(320);
      velocity = createDoubleFBO(simRes.width, simRes.height, gl.LINEAR);
      dye = createDoubleFBO(dyeRes.width, dyeRes.height, gl.LINEAR);
      divergence = createFBO(simRes.width, simRes.height, gl.NEAREST);
      curl = createFBO(simRes.width, simRes.height, gl.NEAREST);
      pressure = createDoubleFBO(simRes.width, simRes.height, gl.NEAREST);
    }

    function clearEngine() {
      gl.bindFramebuffer(gl.FRAMEBUFFER, null);
      gl.clearColor(0, 0, 0, 0);
      gl.clear(gl.COLOR_BUFFER_BIT);
    }

    function step(dt, t) {
      // Gentle ambient screensaver drift when pointer is idle
      if (t - lastIdleSplat > 2.4 && t - lastMoveTime > 1.8) {
        lastIdleSplat = t;
        const px = 0.25 + Math.random() * 0.5;
        const py = 0.25 + Math.random() * 0.5;
        const ang = t * 0.7 + Math.random() * Math.PI * 2;
        const c = themeDyeColor(Math.random());
        splat(px, py, Math.cos(ang) * 90, Math.sin(ang) * 90, [c[0] * 0.42, c[1] * 0.42, c[2] * 0.42]);
      }

      gl.disable(gl.BLEND);

      curlProg.use();
      gl.uniform2f(curlProg.uniforms.texelSize, velocity.texelSizeX, velocity.texelSizeY);
      gl.uniform1i(curlProg.uniforms.uVelocity, velocity.read.attach(0));
      blit(curl);

      vorticityProg.use();
      gl.uniform2f(vorticityProg.uniforms.texelSize, velocity.texelSizeX, velocity.texelSizeY);
      gl.uniform1i(vorticityProg.uniforms.uVelocity, velocity.read.attach(0));
      gl.uniform1i(vorticityProg.uniforms.uCurl, curl.attach(1));
      gl.uniform1f(vorticityProg.uniforms.curl, 18.0);
      gl.uniform1f(vorticityProg.uniforms.dt, dt);
      blit(velocity.write);
      velocity.swap();

      divergenceProg.use();
      gl.uniform2f(divergenceProg.uniforms.texelSize, velocity.texelSizeX, velocity.texelSizeY);
      gl.uniform1i(divergenceProg.uniforms.uVelocity, velocity.read.attach(0));
      blit(divergence);

      clearProg.use();
      gl.uniform1i(clearProg.uniforms.uTexture, pressure.read.attach(0));
      gl.uniform1f(clearProg.uniforms.value, 0.8);
      blit(pressure.write);
      pressure.swap();

      pressureProg.use();
      gl.uniform2f(pressureProg.uniforms.texelSize, velocity.texelSizeX, velocity.texelSizeY);
      gl.uniform1i(pressureProg.uniforms.uDivergence, divergence.attach(0));
      for (let i = 0; i < 8; i++) {
        gl.uniform1i(pressureProg.uniforms.uPressure, pressure.read.attach(1));
        blit(pressure.write);
        pressure.swap();
      }

      gradSubProg.use();
      gl.uniform2f(gradSubProg.uniforms.texelSize, velocity.texelSizeX, velocity.texelSizeY);
      gl.uniform1i(gradSubProg.uniforms.uPressure, pressure.read.attach(0));
      gl.uniform1i(gradSubProg.uniforms.uVelocity, velocity.read.attach(1));
      blit(velocity.write);
      velocity.swap();

      advectionProg.use();
      gl.uniform2f(advectionProg.uniforms.texelSize, velocity.texelSizeX, velocity.texelSizeY);
      gl.uniform1i(advectionProg.uniforms.uVelocity, velocity.read.attach(0));
      gl.uniform1i(advectionProg.uniforms.uSource, velocity.read.attach(0));
      gl.uniform1f(advectionProg.uniforms.dt, dt);
      gl.uniform1f(advectionProg.uniforms.dissipation, 0.985);
      blit(velocity.write);
      velocity.swap();

      gl.uniform1i(advectionProg.uniforms.uVelocity, velocity.read.attach(0));
      gl.uniform1i(advectionProg.uniforms.uSource, dye.read.attach(1));
      gl.uniform1f(advectionProg.uniforms.dissipation, 0.975);
      blit(dye.write);
      dye.swap();

      displayProg.use();
      gl.uniform1i(displayProg.uniforms.uTexture, dye.read.attach(0));
      gl.uniform1f(displayProg.uniforms.uMaxAlpha, palette.isLight ? 0.24 : 0.34);
      gl.uniform1f(displayProg.uniforms.uAlphaGain, palette.isLight ? 0.26 : 0.38);
      blit(null);
    }

    return {
      step,
      resize: resizeEngine,
      clear: clearEngine,
      splatPointer(x, y, dx, dy) {
        const c = themeDyeColor(Math.sin(performance.now() * 0.001) * 0.5 + 0.5);
        splat(x, y, dx * 4.5, dy * 4.5, [c[0] * 0.55, c[1] * 0.55, c[2] * 0.55]);
      },
      splatBurst(x, y) {
        const c = themeDyeColor(0.2);
        for (let k = 0; k < 4; k++) {
          const a = (k / 4) * Math.PI * 2 + 0.4;
          splat(x, y, Math.cos(a) * 140, Math.sin(a) * 140, [c[0] * 0.48, c[1] * 0.48, c[2] * 0.48]);
        }
      }
    };
  }

  function drawKvMatrix(dt, t) {
    ctx.clearRect(0, 0, width, height);
    const { accentRgb, inkRgb, isLight } = palette;
    const step = 22;
    const blockW = 12;
    const blockH = 7;
    const total = kvCols * kvRows;
    if (kvBlocks.length !== total) initKvMatrix();

    // Smoothly interpolate KV occupancy when switching conversations or resetting
    displayKvPos += (kvPos - displayKvPos) * Math.min(1, dt * 7);
    if (Math.abs(kvPos - displayKvPos) < 0.5) displayKvPos = kvPos;
    const kvRatio = Math.max(0, Math.min(1, displayKvPos / Math.max(1, kvMax)));
    const filledCells = displayKvPos > 0 ? Math.max(1, Math.floor(kvRatio * total)) : 0;
    const activeHead = Math.min(total - 1, filledCells);

    // Subtle idle defragmentation shimmer + live token write-head pulse
    if (Math.random() < (inferenceActive ? 0.65 : 0.12)) {
      const idx = inferenceActive
        ? Math.max(0, Math.min(total - 1, activeHead + Math.floor((Math.random() - 0.5) * 18)))
        : Math.floor(Math.random() * total);
      kvBlocks[idx] = 1.0;
    }

    for (let r = 0; r < kvRows; r++) {
      const y = r * step + (step - blockH) * 0.5;
      for (let c = 0; c < kvCols; c++) {
        const idx = r * kvCols + c;
        const x = c * step + (step - blockW) * 0.5;
        kvBlocks[idx] = Math.max(0, kvBlocks[idx] - dt * (inferenceActive ? 1.4 : 0.45));

        const breathe = 0.5 + 0.5 * Math.sin(c * 0.35 + r * 0.25 + t * 0.75);
        const isFilled = idx < filledCells;
        const isHead = inferenceActive && Math.abs(idx - activeHead) < 6;

        const baseAlpha = isLight ? 0.032 : 0.030;
        let alpha = baseAlpha + breathe * 0.022 + kvBlocks[idx] * 0.075;
        if (isFilled) alpha += isLight ? 0.065 : 0.075;
        if (isHead) alpha += 0.16 * (0.5 + 0.5 * Math.sin(t * 14)) + tokenPulse * 0.14;

        const useAccent = isHead || (isFilled && kvBlocks[idx] > 0.35);
        const rgb = useAccent ? accentRgb : inkRgb;
        ctx.fillStyle = `rgba(${rgb.r}, ${rgb.g}, ${rgb.b}, ${Math.min(0.45, alpha).toFixed(3)})`;
        ctx.fillRect(x, y, blockW, blockH);
      }
    }
  }

  function drawTokenStream(dt) {
    ctx.clearRect(0, 0, width, height);
    if (tokenTracks.length === 0) initTokenStream();
    const { accentRgb, inkRgb, isLight } = palette;
    const boost = inferenceActive ? 1.65 : 1.0;

    ctx.lineCap = 'round';
    for (let i = 0; i < tokenTracks.length; i++) {
      const tr = tokenTracks[i];
      tr.y += tr.speed * boost * dt;
      tr.spark = Math.max(0, tr.spark - dt * 1.8);
      if (inferenceActive && Math.random() < 0.025) tr.spark = 1.0;

      const totalLen = tr.segs * 26;
      if (tr.y - totalLen > height + 20) {
        tr.y = -20 - Math.random() * 140;
      }

      for (let s = 0; s < tr.segs; s++) {
        const sy = tr.y - s * 26;
        if (sy < -20 || sy > height + 20) continue;
        const isHead = s === 0;
        const fade = 1 - s / tr.segs;
        const useAccent = isHead && (tr.accent || tr.spark > 0.2 || inferenceActive);
        const rgb = useAccent ? accentRgb : inkRgb;
        const alpha = fade * (useAccent ? (isLight ? 0.26 : 0.28) : (isLight ? 0.11 : 0.10));

        ctx.strokeStyle = `rgba(${rgb.r}, ${rgb.g}, ${rgb.b}, ${alpha.toFixed(3)})`;
        ctx.lineWidth = isHead ? 2.0 : 1.4;
        ctx.beginPath();
        ctx.moveTo(tr.x, sy);
        ctx.lineTo(tr.x, sy - (isHead ? 14 : 9));
        ctx.stroke();
      }
    }
  }

  function updateRipples(dt) {
    for (let i = ripples.length - 1; i >= 0; i--) {
      const rp = ripples[i];
      rp.radius += 260 * dt;
      rp.strength -= 1.15 * dt;
      if (rp.strength <= 0) ripples.splice(i, 1);
    }
  }

  function tick(now) {
    rafId = 0;
    if (mode === 'none' || document.hidden) return;

    const minFrameMs = (mode === 'fluid' || mode === 'telemetry-pulse') ? 0 : (1000 / 30);
    if (minFrameMs > 0 && lastFrameMs && now - lastFrameMs < minFrameMs) {
      rafId = requestAnimationFrame(tick);
      return;
    }
    const dt = lastFrameMs ? Math.min(0.05, (now - lastFrameMs) / 1000) : 0.025;
    lastFrameMs = now;
    tokenPulse = Math.max(0, tokenPulse - dt * 2.8);
    updateRipples(dt);
    const t = now * 0.001;

    function fmtK(n) {
      return n >= 1000 ? `${(n / 1000).toFixed(1)}k` : String(Math.round(n));
    }

    function drawTelemetryPulse(dt, t) {
      ctx.clearRect(0, 0, width, height);
      displayKvPos += (kvPos - displayKvPos) * Math.min(1, dt * 6);
      const targetTps = inferenceActive ? liveTps : 0;
      displayTps += (targetTps - displayTps) * Math.min(1, dt * 7);

      // Push new sparkline sample every ~18ms for buttery smooth native-Hz scrolling
      tpsSampleAccum += dt;
      while (tpsSampleAccum >= 0.018) {
        tpsSampleAccum -= 0.018;
        for (let i = 0; i < TPS_HIST_LEN - 1; i++) tpsHistory[i] = tpsHistory[i + 1];
        const idleBreath = Math.sin(t * 1.4) * 1.2 + Math.sin(t * 0.55) * 0.8;
        tpsHistory[TPS_HIST_LEN - 1] = inferenceActive ? Math.max(2, displayTps) : Math.max(0, 2.2 + idleBreath);
      }

      const { r, g, b } = palette.accentRgb;
      const isL = palette.isLight;
      const baseY = height - 88;
      const maxH = Math.min(110, height * 0.16);
      const scaleMax = Math.max(80, peakTps * 1.15);
      const padX = width > 680 ? 48 : 16;
      const spanW = Math.max(100, width - padX * 2);

      // Subtle horizontal reference baseline
      ctx.beginPath();
      ctx.moveTo(padX, baseY);
      ctx.lineTo(padX + spanW, baseY);
      ctx.strokeStyle = `rgba(${r},${g},${b},${isL ? 0.07 : 0.06})`;
      ctx.lineWidth = 1;
      ctx.stroke();

      // Build smooth sparkline path
      const pts = [];
      for (let i = 0; i < TPS_HIST_LEN; i++) {
        const frac = i / (TPS_HIST_LEN - 1);
        const x = padX + frac * spanW;
        const val = tpsHistory[i];
        const norm = Math.min(1, val / scaleMax);
        const y = baseY - norm * maxH;
        pts.push([x, y]);
      }

      // Soft vertical gradient fill under waveform
      const grad = ctx.createLinearGradient(0, baseY - maxH, 0, baseY);
      grad.addColorStop(0, `rgba(${r},${g},${b},${isL ? 0.16 : 0.14})`);
      grad.addColorStop(1, `rgba(${r},${g},${b},0.0)`);
      ctx.beginPath();
      ctx.moveTo(pts[0][0], baseY);
      for (let i = 0; i < pts.length; i++) ctx.lineTo(pts[i][0], pts[i][1]);
      ctx.lineTo(pts[pts.length - 1][0], baseY);
      ctx.closePath();
      ctx.fillStyle = grad;
      ctx.fill();

      // Crisp glowing sparkline stroke
      ctx.beginPath();
      ctx.moveTo(pts[0][0], pts[0][1]);
      for (let i = 1; i < pts.length - 1; i++) {
        const mx = (pts[i][0] + pts[i + 1][0]) * 0.5;
        const my = (pts[i][1] + pts[i + 1][1]) * 0.5;
        ctx.quadraticCurveTo(pts[i][0], pts[i][1], mx, my);
      }
      const last = pts[pts.length - 1];
      ctx.lineTo(last[0], last[1]);
      ctx.strokeStyle = `rgba(${r},${g},${b},${inferenceActive ? (isL ? 0.55 : 0.62) : (isL ? 0.24 : 0.26)})`;
      ctx.lineWidth = inferenceActive ? 1.8 : 1.3;
      ctx.stroke();

      // Leading pulse dot
      const dotR = 2.4 + tokenPulse * 2.6;
      ctx.beginPath();
      ctx.arc(last[0], last[1], dotR, 0, Math.PI * 2);
      ctx.fillStyle = `rgba(${r},${g},${b},${inferenceActive ? 0.85 : 0.35})`;
      ctx.fill();

      // Subtle desktop-only corner telemetry HUD (hidden on phone <= 680px)
      if (width > 680) {
        const kvPct = kvMax > 0 ? Math.min(100, (displayKvPos / kvMax) * 100) : 0;
        const tpsTxt = inferenceActive && displayTps > 0.5
          ? `${displayTps.toFixed(1)} tok/s`
          : (peakTps > 0.5 ? `idle · peak ${peakTps.toFixed(1)} tok/s` : 'idle');
        const hud = `${tpsTxt}  ·  ${fmtK(displayKvPos)} / ${fmtK(kvMax)} KV (${kvPct.toFixed(1)}%)`;
        ctx.font = '500 11px ui-monospace, SFMono-Regular, Menlo, monospace';
        ctx.fillStyle = `rgba(${r},${g},${b},${isL ? 0.38 : 0.34})`;
        ctx.fillText(hud, padX, height - 10);
      }
    }

    function drawDotRadar(dt, t) {
      ctx.clearRect(0, 0, width, height);
      displayKvPos += (kvPos - displayKvPos) * Math.min(1, dt * 6);
      const targetTps = inferenceActive ? liveTps : 0;
      displayTps += (targetTps - displayTps) * Math.min(1, dt * 7);
      if (tokenPulse > 0.85) radarWave = 0.01;
      if (radarWave > 0) {
        radarWave += dt * 520;
        if (radarWave > Math.max(width, height) * 0.9) radarWave = 0;
      }

      const { r, g, b } = palette.accentRgb;
      const isL = palette.isLight;
      const step = width > 680 ? 30 : 26;
      const cx = width * 0.5;
      const cy = height * 0.5;
      const kvFrac = kvMax > 0 ? Math.min(1, displayKvPos / kvMax) : 0;
      const cols = Math.floor(width / step);
      const rows = Math.floor(height / step);
      const offX = (width - (cols - 1) * step) * 0.5;
      const offY = (height - (rows - 1) * step) * 0.5;
      const filledCols = Math.round(kvFrac * cols);

      for (let row = 0; row < rows; row++) {
        const y = offY + row * step;
        const isKvBarRow = (row === rows - 2);
        for (let col = 0; col < cols; col++) {
          const x = offX + col * step;
          let alpha = isL ? 0.065 : 0.075;
          let rad = 1.1;

          // Subtle cursor proximity glow
          if (mouseX > -1000) {
            const dx = x - mouseX, dy = y - mouseY;
            const d2 = dx * dx + dy * dy;
            if (d2 < 22500) {
              const boost = 1 - Math.sqrt(d2) / 150;
              alpha += boost * 0.24;
              rad += boost * 1.1;
            }
          }

          // Radial token pulse ring
          if (radarWave > 0) {
            const dist = Math.hypot(x - cx, y - cy);
            const ringDiff = Math.abs(dist - radarWave);
            if (ringDiff < 42) {
              const rb = (1 - ringDiff / 42) * 0.28;
              alpha += rb;
              rad += rb * 2.2;
            }
          }

          // Bottom dot row subtly encodes KV cache fill %
          if (isKvBarRow && col < filledCols) {
            alpha = Math.max(alpha, isL ? 0.34 : 0.38);
            rad = Math.max(rad, 1.7);
          }

          ctx.beginPath();
          ctx.arc(x, y, rad, 0, Math.PI * 2);
          ctx.fillStyle = `rgba(${r},${g},${b},${Math.min(0.65, alpha)})`;
          ctx.fill();
        }
      }

      if (width > 680) {
        const kvPct = (kvFrac * 100).toFixed(1);
        const tpsTxt = inferenceActive && displayTps > 0.5 ? `${displayTps.toFixed(1)} tok/s` : 'ready';
        ctx.font = '500 11px ui-monospace, SFMono-Regular, Menlo, monospace';
        ctx.fillStyle = `rgba(${r},${g},${b},${isL ? 0.36 : 0.32})`;
        ctx.fillText(`${tpsTxt}  ·  KV ${kvPct}%`, offX, height - 18);
      }
    }

    if (mode === 'telemetry-pulse') {
      drawTelemetryPulse(dt, t);
    } else if (mode === 'dot-radar') {
      drawDotRadar(dt, t);
    } else if (mode === 'constellation') {
      drawConstellation(dt);
    } else if (mode === 'flow-field') {
      drawFlowField(dt, t);
    } else if (mode === 'fluid') {
      // Only pause fluid during inference on localhost (same PC sharing RTX 3050); phone/LAN devices keep full-speed fluid!
      const isLocalPc = (location.hostname === '127.0.0.1' || location.hostname === 'localhost');
      if (fluidEngine && !(inferenceActive && isLocalPc)) fluidEngine.step(dt, t);
    } else if (mode === 'kv-matrix') {
      drawKvMatrix(dt, t);
    } else if (mode === 'token-stream') {
      drawTokenStream(dt);
    }

    rafId = requestAnimationFrame(tick);
  }

  function syncMode(nextMode) {
    mode = nextMode || 'none';
    if (rafId) {
      cancelAnimationFrame(rafId);
      rafId = 0;
    }
    ctx.clearRect(0, 0, width, height);
    lastFrameMs = 0;
    ripples = [];

    if (mode === 'fluid') {
      canvas.style.opacity = '0';
      canvas.style.display = 'none';
      fluidCanvas.style.display = 'block';
      fluidCanvas.style.opacity = '0';
      if (!fluidEngine) fluidEngine = createFluidEngine(fluidCanvas);
      if (fluidEngine) fluidEngine.clear();
      requestAnimationFrame(() => { fluidCanvas.style.opacity = '1'; });
    } else {
      fluidCanvas.style.opacity = '0';
      fluidCanvas.style.display = 'none';
      canvas.style.display = 'block';
      if (fluidEngine) fluidEngine.clear();
    }

    if (mode !== 'none') {
      refreshPalette();
      if (mode === 'constellation' && nodes.length === 0) initConstellation();
      if (mode === 'flow-field') {
        if (flowParticles.length === 0) initFlowField();
        const t0 = performance.now() * 0.001;
        for (let s = 0; s < 14; s++) drawFlowField(0.033, t0 + s * 0.033);
      }
      if (mode === 'kv-matrix' && kvBlocks.length === 0) initKvMatrix();
      if (mode === 'token-stream' && tokenTracks.length === 0) initTokenStream();
      if (mode !== 'fluid') {
        canvas.style.opacity = '0';
        requestAnimationFrame(() => { canvas.style.opacity = '1'; });
      }
      rafId = requestAnimationFrame(tick);
    } else {
      canvas.style.opacity = '0';
    }
  }

  window.addEventListener('resize', resize);
  window.addEventListener('mousemove', e => {
    const firstMove = !mouseActive || prevMouseX < -9000;
    prevMouseX = firstMove ? e.clientX : mouseX;
    prevMouseY = firstMove ? e.clientY : mouseY;
    mouseX = e.clientX;
    mouseY = e.clientY;
    mouseActive = true;
    lastMoveTime = performance.now() * 0.001;

    if (mode === 'fluid' && fluidEngine && width > 0 && height > 0) {
      const dx = Math.max(-55, Math.min(55, mouseX - prevMouseX));
      const dy = Math.max(-55, Math.min(55, prevMouseY - mouseY));
      if (dx * dx + dy * dy > 0.25) {
        fluidEngine.splatPointer(mouseX / width, 1 - mouseY / height, dx, dy);
      }
    }
  }, { passive: true });
  window.addEventListener('mouseleave', () => {
    mouseActive = false;
  });
  window.addEventListener('click', e => {
    if (mode === 'none') return;
    if (mode === 'fluid' && fluidEngine && width > 0 && height > 0) {
      fluidEngine.splatBurst(e.clientX / width, 1 - e.clientY / height);
      return;
    }
    ripples.push({ x: e.clientX, y: e.clientY, radius: 4, strength: 1 });
    if (ripples.length > 5) ripples.shift();
  }, { passive: true });

  window.addEventListener('flint:inference', e => {
    const d = e.detail || {};
    if (typeof d.kvPos === 'number') kvPos = d.kvPos;
    if (typeof d.kvMax === 'number' && d.kvMax > 0) kvMax = d.kvMax;
    if (typeof d.tps === 'number' && d.tps > 0) {
      liveTps = d.tps;
      if (d.tps > peakTps) peakTps = d.tps;
    }
    if (d.phase === 'start' || d.phase === 'prefill') {
      inferenceActive = true;
      tokenPulse = 1;
    } else if (d.phase === 'token') {
      inferenceActive = true;
      tokenPulse = 1;
    } else if (d.phase === 'end' || d.phase === 'sync') {
      inferenceActive = false;
    }
  });
  document.addEventListener('visibilitychange', () => {
    if (!document.hidden && mode !== 'none' && !rafId) {
      lastFrameMs = 0;
      rafId = requestAnimationFrame(tick);
    }
  });

  window.addEventListener('flint:themechange', e => {
    refreshPalette();
    renderDitheredGlow();
    const next = e.detail?.bgAnimation || document.documentElement.dataset.bgAnimation || 'none';
    if (next !== mode) syncMode(next);
  });

  refreshPalette();
  resize();
  syncMode(document.documentElement.dataset.bgAnimation || 'none');
})();
