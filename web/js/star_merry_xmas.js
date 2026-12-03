// ⭐ Star Merry XMas - a frameless christmas tree for the canvas.
// Vector-drawn in the node's foreground pass: transparent body, layered fir
// tiers with snow, baubles, a glowing star and strings of blinking lights.
// Lights phase-animate off a per-node timer; bauble/light positions are
// deterministic per node id so nothing jumps around between frames.

const { app } = window.comfyAPI.app;

const LIGHT_COLORS = ["#ff3b30", "#ffd60a", "#0aff70", "#40c8ff", "#c64bff"];
const BAUBLE_COLORS = ["#d92626", "#e6b800", "#2f6fd0", "#8a2fbf", "#e06a00"];

// deterministic tiny PRNG so decoration layout is stable per node
function mulberry32(seed) {
    let a = seed >>> 0;
    return function () {
        a |= 0; a = (a + 0x6D2B79F5) | 0;
        let t = Math.imul(a ^ (a >>> 15), 1 | a);
        t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
        return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
}

function star5(ctx, cx, cy, rOuter, rInner) {
    ctx.beginPath();
    for (let i = 0; i < 10; i++) {
        const r = i % 2 === 0 ? rOuter : rInner;
        const a = -Math.PI / 2 + (i * Math.PI) / 5;
        const x = cx + r * Math.cos(a), y = cy + r * Math.sin(a);
        if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
    }
    ctx.closePath();
}

function drawTree(ctx, w, h, time, seed) {
    const rnd = mulberry32(seed);
    const cx = w / 2;

    // layout: star at top, 4 fir tiers, trunk at bottom
    const starR = w * 0.09;
    const top = starR * 1.4;
    const trunkH = h * 0.08;
    const treeBottom = h - trunkH;
    const treeTop = top + starR * 0.9;
    const tiers = 4;
    const tierH = (treeBottom - treeTop) / tiers;
    const maxW = w * 0.88;

    // star glow + star
    const glowPulse = 0.75 + 0.25 * Math.sin(time * 2.2);
    const grad = ctx.createRadialGradient(cx, top, 0, cx, top, starR * 2.6 * glowPulse);
    grad.addColorStop(0, "rgba(255,230,120,0.55)");
    grad.addColorStop(1, "rgba(255,230,120,0)");
    ctx.fillStyle = grad;
    ctx.fillRect(cx - starR * 3, top - starR * 3, starR * 6, starR * 6);
    star5(ctx, cx, top, starR, starR * 0.45);
    ctx.fillStyle = "#ffd83d";
    ctx.fill();
    ctx.strokeStyle = "#b8860b";
    ctx.lineWidth = Math.max(1, w * 0.004);
    ctx.stroke();

    // trunk
    ctx.fillStyle = "#5a3a22";
    const trunkW = w * 0.09;
    ctx.fillRect(cx - trunkW / 2, treeBottom - tierH * 0.12, trunkW, trunkH + tierH * 0.12);

    // fir tiers back-to-front with snow, plus decorations
    const bulbs = [];   // collected light positions, drawn last (on top)
    for (let t = 0; t < tiers; t++) {
        const yTop = treeTop + t * tierH * 0.82;
        const yBot = yTop + tierH * 1.15;
        const halfTop = (maxW / 2) * (t / tiers) * 0.55;
        const halfBot = (maxW / 2) * ((t + 1) / tiers);
        const shade = 0.75 + 0.25 * (t / tiers);

        // fir triangle (slightly scalloped bottom edge for a branchy look)
        ctx.beginPath();
        ctx.moveTo(cx, yTop);
        const steps = 7;
        for (let i = 0; i <= steps; i++) {
            const f = i / steps;
            const x = cx - halfTop - (halfBot - halfTop) * f;
            const y = yTop + (yBot - yTop) * f + (i % 2 === 0 ? 0 : tierH * 0.07);
            ctx.lineTo(x, y);
        }
        for (let i = steps; i >= 0; i--) {
            const f = i / steps;
            const x = cx + halfTop + (halfBot - halfTop) * f;
            const y = yTop + (yBot - yTop) * f + (i % 2 === 0 ? 0 : tierH * 0.07);
            ctx.lineTo(x, y);
        }
        ctx.closePath();
        const g = Math.round(110 * shade);
        ctx.fillStyle = `rgb(${Math.round(16 * shade)},${g},${Math.round(52 * shade)})`;
        ctx.fill();

        // snow line along the upper left/right edges
        ctx.strokeStyle = "rgba(240,248,255,0.85)";
        ctx.lineWidth = Math.max(1.2, w * 0.008);
        ctx.lineCap = "round";
        ctx.beginPath();
        ctx.moveTo(cx, yTop + 1);
        ctx.lineTo(cx - halfTop - (halfBot - halfTop) * 0.55, yTop + (yBot - yTop) * 0.55);
        ctx.moveTo(cx, yTop + 1);
        ctx.lineTo(cx + halfTop + (halfBot - halfTop) * 0.55, yTop + (yBot - yTop) * 0.55);
        ctx.stroke();

        // baubles inside the tier body
        const nB = 2 + t;
        for (let i = 0; i < nB; i++) {
            const fy = 0.35 + rnd() * 0.5;
            const y = yTop + (yBot - yTop) * fy;
            const halfAtY = halfTop + (halfBot - halfTop) * fy;
            const x = cx + (rnd() * 2 - 1) * halfAtY * 0.62;
            const r = Math.max(2, w * (0.016 + rnd() * 0.008));
            ctx.beginPath();
            ctx.arc(x, y, r, 0, Math.PI * 2);
            ctx.fillStyle = BAUBLE_COLORS[Math.floor(rnd() * BAUBLE_COLORS.length)];
            ctx.fill();
            ctx.beginPath();
            ctx.arc(x - r * 0.3, y - r * 0.3, r * 0.35, 0, Math.PI * 2);
            ctx.fillStyle = "rgba(255,255,255,0.5)";
            ctx.fill();
        }

        // light string along the scalloped bottom edge
        const nL = 4 + t * 2;
        for (let i = 0; i <= nL; i++) {
            const f = i / nL;
            const y = yTop + (yBot - yTop) * (0.72 + 0.2 * f) + (i % 2 === 0 ? tierH * 0.02 : tierH * 0.09);
            const halfAtY = halfTop + (halfBot - halfTop) * (0.72 + 0.2 * f);
            const spread = (i % 2 === 0 ? -1 : 1) * (0.25 + 0.75 * f);
            bulbs.push({
                x: cx + spread * halfAtY * 0.8,
                y,
                color: LIGHT_COLORS[(i + t * 2) % LIGHT_COLORS.length],
                phase: rnd() * Math.PI * 2,
                speed: 1.6 + rnd() * 1.6,
            });
        }
    }

    // wire of the light strings
    // (kept subtle - the bulbs are the show)
    for (const b of bulbs) {
        // blinking: smooth sine pulse with per-bulb phase + speed
        const pulse = 0.5 + 0.5 * Math.sin(time * b.speed + b.phase);
        const on = pulse > 0.25;
        const alpha = on ? 0.35 + 0.65 * pulse : 0.12;
        const r = Math.max(1.6, w * 0.012);
        if (on) {
            const gl = ctx.createRadialGradient(b.x, b.y, 0, b.x, b.y, r * 3 * pulse);
            gl.addColorStop(0, "rgba(255,240,180,0.35)");
            gl.addColorStop(1, "rgba(255,240,180,0)");
            ctx.fillStyle = gl;
            ctx.fillRect(b.x - r * 3, b.y - r * 3, r * 6, r * 6);
        }
        ctx.globalAlpha = alpha;
        ctx.beginPath();
        ctx.arc(b.x, b.y, r, 0, Math.PI * 2);
        ctx.fillStyle = b.color;
        ctx.fill();
        ctx.globalAlpha = 1;
    }
}

// litegraph paints an opaque body + title bar no matter what alpha the node colors
// carry, so a truly frameless node has to bypass the body renderer for its type:
// the patched drawNode renders only our foreground art plus a selection hint.
function patchFramelessRender() {
    const proto = window.LiteGraph?.LGraphCanvas?.prototype;
    if (!proto || proto.starXmasFrameless || typeof proto.drawNode !== "function") return;
    const orig = proto.drawNode;
    proto.drawNode = function (node, ctx) {
        if (node.type !== "StarMerryXmas") {
            return orig.call(this, node, ctx);
        }
        // modern litegraph pre-translates the context to the node origin before
        // calling drawNode - drawing happens in node-local coordinates directly
        ctx.save();
        if (node.onDrawForeground) {
            ctx.save();
            node.onDrawForeground(ctx);
            ctx.restore();
        }
        if (node.is_selected || node.selected) {
            ctx.strokeStyle = "rgba(255,214,90,0.75)";
            ctx.lineWidth = 1.5;
            ctx.setLineDash([5, 4]);
            ctx.strokeRect(-2, -2, node.size[0] + 4, node.size[1] + 4);
            ctx.setLineDash([]);
        }
        ctx.restore();
    };
    proto.starXmasFrameless = true;
}

app.registerExtension({
    name: "starnodes.merryXmas",
    setup() {
        patchFramelessRender();
    },
    async beforeRegisterNodeDef(nodeType, nodeData, app) {
        if (nodeData.name !== "StarMerryXmas") return;

        nodeType.prototype.onNodeCreated = function () {
            const node = this;
            // frameless: transparent body + title bar, the tree is all you see
            node.color = "rgba(0,0,0,0)";
            node.bgcolor = "rgba(0,0,0,0)";
            node.title = "";
            node.setSize([220, 300]);
            node.resizable = true;

            const seed = (node.id ?? 1) * 7919 + 17;

            node.onDrawForeground = function (ctx) {
                const [w, h] = node.size;
                const time = (node.starXmasT || 0) / 1000;
                // pad inside the invisible body, overdraw the title area too
                ctx.save();
                ctx.translate(6, 6);
                drawTree(ctx, w - 12, h - 12, time, seed);
                ctx.restore();
            };

            // blinking driver: light-weight interval, cleaned up with the node
            node.starXmasT = 0;
            let last = performance.now();
            node.starXmasTimer = setInterval(() => {
                const now = performance.now();
                node.starXmasT += now - last;
                last = now;
                node.graph?.setDirtyCanvas?.(true, false);
            }, 90);

            const origRemoved = node.onRemoved;
            node.onRemoved = function () {
                if (node.starXmasTimer) clearInterval(node.starXmasTimer);
                origRemoved?.apply(this, arguments);
            };
        };
    },
});
