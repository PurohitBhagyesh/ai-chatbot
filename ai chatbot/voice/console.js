const controllers = new WeakMap();
const softVoiceName = /\b(?:female|samantha|ava|allison|aria|jenny|jessa|susan|siri|zira|veena|lekha|madhurima|aditi|hazel|sonia|karen|moira|tessa|fiona|tina|victoria)\b|^google us english$/i;
const previews = {
    "en-IN": "Hi! I'm ready whenever you are.",
    "en-US": "Hi! I'm ready whenever you are.",
    "hi-IN": "नमस्ते! आप जब चाहें, हम बात कर सकते हैं।",
};

export function selectPlaybackVoice(voices, language, preferredVoice) {
    const explicit = voices.find(voice => voice.voiceURI === preferredVoice);
    if (explicit) return explicit;

    const matching = voices.filter(voice => voice.lang.split("-")[0] === language.split("-")[0]);
    const byPreference = (a, b) => Number(b.lang === language) - Number(a.lang === language)
        || Number(b.localService) - Number(a.localService);
    return matching.filter(voice => softVoiceName.test(voice.name)).sort(byPreference)[0]
        || matching.sort(byPreference)[0];
}


const captureProcessor = `
class LocalChatCapture extends AudioWorkletProcessor {
    constructor() {
        super();
        this.buffer = new Float32Array(Math.round(sampleRate / 20));
        this.used = 0;
    }
    process(inputs) {
        const input = inputs[0]?.[0];
        if (!input) return true;
        for (const sample of input) {
            this.buffer[this.used++] = sample;
            if (this.used === this.buffer.length) {
                this.port.postMessage(this.buffer, [this.buffer.buffer]);
                this.buffer = new Float32Array(Math.round(sampleRate / 20));
                this.used = 0;
            }
        }
        return true;
    }
}
registerProcessor("local-chat-capture", LocalChatCapture);
`;

async function encodeWav(chunks, sampleRate) {
    const frameCount = chunks.reduce((total, chunk) => total + chunk.length, 0);
    const targetRate = 16000;
    const render = new OfflineAudioContext(1, Math.ceil(frameCount * targetRate / sampleRate), targetRate);
    const joined = render.createBuffer(1, frameCount, sampleRate);
    const samples = joined.getChannelData(0);
    let offset = 0;
    for (const chunk of chunks) {
        samples.set(chunk, offset);
        offset += chunk.length;
    }
    const source = render.createBufferSource();
    source.buffer = joined;
    source.connect(render.destination);
    source.start();
    const pcm = (await render.startRendering()).getChannelData(0);
    const wav = new DataView(new ArrayBuffer(44 + pcm.length * 2));
    function tag(offset, value) {
        for (let i = 0; i < value.length; i++) wav.setUint8(offset + i, value.charCodeAt(i));
    }
    tag(0, "RIFF");
    wav.setUint32(4, wav.byteLength - 8, true);
    tag(8, "WAVE");
    tag(12, "fmt ");
    wav.setUint32(16, 16, true);
    wav.setUint16(20, 1, true);
    wav.setUint16(22, 1, true);
    wav.setUint32(24, targetRate, true);
    wav.setUint32(28, targetRate * 2, true);
    wav.setUint16(32, 2, true);
    wav.setUint16(34, 16, true);
    tag(36, "data");
    wav.setUint32(40, pcm.length * 2, true);
    for (let i = 0; i < pcm.length; i++) {
        const sample = Math.max(-1, Math.min(1, pcm[i]));
        wav.setInt16(44 + i * 2, sample * (sample < 0 ? 32768 : 32767), true);
    }
    const data = new Uint8Array(wav.buffer);
    let binary = "";
    for (let i = 0; i < data.length; i += 8192) binary += String.fromCharCode(...data.subarray(i, i + 8192));
    return btoa(binary);
}

function alignComposerControls(root) {
    const host = root.host ?? root.getRootNode?.().host ?? root;
    const composer = host.closest?.(".st-key-chat_composer");
    if (!composer) return { schedule() {}, stop() {} };

    const controls = root.querySelector(".voice-console");
    const editor = composer.querySelector('[data-testid="stChatInput"]');
    let adjustment = 0;
    let frame = 0;

    function measure() {
        frame = 0;
        const send = composer.querySelector('[data-testid="stChatInputSubmitButton"], [data-testid="stChatInputStopButton"]');
        if (!send || composer.clientWidth < 280) {
            composer.style.removeProperty("--composer-actions-offset");
            composer.style.removeProperty("--composer-popover-offset");
            adjustment = 0;
            return;
        }
        const sendRect = send.getBoundingClientRect();
        const controlsRect = controls.getBoundingClientRect();
        const composerRect = composer.getBoundingClientRect();
        const center = rect => rect.top + rect.height / 2;
        const delta = center(sendRect) - center(controlsRect);
        if (Math.abs(delta) >= .5) {
            adjustment += delta;
            composer.style.setProperty("--composer-actions-offset", `${adjustment}px`);
        }
        const updatedControlsRect = controls.getBoundingClientRect();
        const popoverOffset = Math.max(0, Math.round(updatedControlsRect.top - composerRect.top));
        composer.style.setProperty("--composer-popover-offset", `${popoverOffset}px`);
    }

    function schedule() {
        if (!frame) frame = requestAnimationFrame(measure);
    }

    const observer = new ResizeObserver(schedule);
    observer.observe(composer);
    observer.observe(controls);
    if (editor) observer.observe(editor);
    schedule();

    return {
        schedule,
        stop() {
            observer.disconnect();
            if (frame) cancelAnimationFrame(frame);
            composer.style.removeProperty("--composer-actions-offset");
            composer.style.removeProperty("--composer-popover-offset");
        },
    };
}

function createConsole(root) {
    const alignment = alignComposerControls(root);
    const start = root.querySelector(".voice-start");
    const options = root.querySelector(".voice-options");
    const speak = root.querySelector(".voice-speak");
    const interrupt = root.querySelector(".voice-interrupt");
    const status = root.querySelector(".voice-state");
    const feedback = root.querySelector(".voice-feedback");
    const meter = root.querySelector(".voice-meter span");
    const language = root.querySelector(".voice-language");
    const micMode = root.querySelector(".mic-mode");
    const voiceChoice = root.querySelector(".voice-choice");
    const preview = root.querySelector(".voice-preview");
    const synthesis = window.speechSynthesis;
    const supported = Boolean(navigator.mediaDevices?.getUserMedia && window.AudioContext && window.AudioWorkletNode);
    let data, notify;
    let active = false, modePending = false;
    let state = "idle";
    let stream, audio, processor, utterance, playbackContext, playbackSource;
    let generation = 0, playbackRevision = 0;
    let pending = null;
    let replyTimer;
    let frames = [], heard = false, loudFrames = 0, quietFrames = 0, idleFrames = 0;

    function show(next, message) {
        state = next;
        status.textContent = message;
        const handsFree = data?.mode === "chat";
        const micLabel = handsFree
            ? (active ? "End hands-free voice chat" : "Start hands-free voice chat")
            : (next === "listening" ? "Send voice message" : "Record a voice message");
        start.setAttribute("aria-label", micLabel);
        start.title = active ? micLabel + " · " + message : micLabel;
        start.setAttribute("aria-pressed", String(active));
        start.disabled = !supported || modePending || (!handsFree && next === "thinking");
        micMode.textContent = handsFree ? "Chat-to-chat" : "Default";
        const switchLabel = handsFree ? "Switch to Default" : "Switch to Chat-to-chat";
        micMode.setAttribute("aria-label", switchLabel);
        micMode.title = switchLabel;
        micMode.disabled = modePending;
        feedback.textContent = message;
        feedback.hidden = options.open || (next === "idle" && message === "Microphone off");
        const reading = !active && (next === "speaking" || next === "preparing");
        speak.disabled = !reading && (active || !data?.lastReply || !(synthesis || useNeural()));
        speak.textContent = reading ? "Stop reading" : "Read last reply";
        interrupt.hidden = !(active && next === "speaking");
        language.disabled = active;
        preview.disabled = active || next === "preparing" || !(synthesis || useNeural());
        voiceChoice.disabled = active || next === "preparing" || !(synthesis || useNeural());
        if (next !== "listening") meter.style.transform = "scaleX(0)";
    }

    function setMicrophone(enabled) {
        for (const track of stream?.getAudioTracks() ?? []) track.enabled = enabled;
    }

    function stopPlayback() {
        playbackRevision += 1;
        if (playbackSource) {
            playbackSource.onended = null;
            playbackSource.stop();
            playbackSource.disconnect();
            playbackSource = null;
        }
        if (utterance) {
            utterance.onend = null;
            utterance.onerror = null;
            utterance = null;
            synthesis.cancel();
        }
    }

    function useNeural() {
        return Boolean(window.AudioContext && data?.neuralVoice && language.value.startsWith("en-") && voiceChoice.value === "");
    }

    function releaseMicrophone() {
        if (processor) {
            processor.port.onmessage = null;
            processor.disconnect();
            processor = null;
        }
        for (const track of stream?.getTracks() ?? []) track.stop();
        stream = null;
        if (audio && audio.state !== "closed") void audio.close().catch(() => {});
        audio = null;
    }

    function end(message = "Microphone off") {
        active = false;
        generation += 1;
        pending = null;
        clearTimeout(replyTimer);
        stopPlayback();
        releaseMicrophone();
        frames = [];
        show("idle", message);
    }

    function listen(message) {
        if (!active) return;
        frames = [];
        heard = false;
        loudFrames = quietFrames = idleFrames = 0;
        setMicrophone(true);
        show("listening", message || (data.mode === "chat"
            ? "Listening · speak when ready"
            : "Recording · tap the microphone again to send"));
    }

    async function sendTurn() {
        if (frames.length < 2 || !audio) {
            end("Speak into the microphone before sending");
            return;
        }
        const handsFree = data.mode === "chat";
        const sampleRate = audio.sampleRate;
        if (handsFree) setMicrophone(false);
        else releaseMicrophone();
        show("thinking", "Transcribing and preparing a reply…");
        const id = crypto.randomUUID();
        const turnGeneration = generation;
        const clip = frames;
        frames = [];
        pending = id;
        try {
            const wav = await encodeWav(clip, sampleRate);
            if (turnGeneration !== generation || !active) return;
            replyTimer = setTimeout(() => end("No reply yet. Start again to continue."), 105000);
            notify("turn", {
                id, chat: data.chat, audio: wav, language: language.value, neural: handsFree && useNeural(),
            });
        } catch {
            if (turnGeneration === generation) end("Could not process the microphone recording.");
        }
    }

    function processFrame({ data: samples }) {
        if (state !== "listening") return;
        const rms = Math.sqrt(samples.reduce((sum, sample) => sum + sample * sample, 0) / samples.length);
        meter.style.transform = `scaleX(${Math.min(1, rms * 8)})`;
        frames.push(samples);
        if (!heard) {
            if (frames.length > 10) frames.shift();
            loudFrames = rms > 0.014 ? loudFrames + 1 : 0;
            if (loudFrames >= 2) heard = true;
            idleFrames += 1;
            if (!heard && idleFrames >= 900) end("Microphone off after 45 seconds of silence");
        } else {
            quietFrames = rms < 0.014 ? quietFrames + 1 : 0;
            if ((data.mode === "chat" && quietFrames >= 17) || frames.length >= 310) void sendTurn();
        }
    }

    async function begin() {
        stopPlayback();
        pending = null;
        clearTimeout(replyTimer);
        options.open = false;
        const request = ++generation;
        active = true;
        show("starting", "Waiting for microphone permission…");
        try {
            audio = new AudioContext();
            const currentAudio = audio;
            await currentAudio.resume();
            if (request !== generation) return;
            const microphone = await navigator.mediaDevices.getUserMedia({
                audio: { echoCancellation: true, noiseSuppression: true, channelCount: 1 },
            });
            if (request !== generation) {
                for (const track of microphone.getTracks()) track.stop();
                return;
            }
            stream = microphone;
            const worklet = URL.createObjectURL(new Blob([captureProcessor], { type: "text/javascript" }));
            try {
                await currentAudio.audioWorklet.addModule(worklet);
            } finally {
                URL.revokeObjectURL(worklet);
            }
            if (request !== generation) return;
            processor = new AudioWorkletNode(currentAudio, "local-chat-capture");
            processor.port.onmessage = processFrame;
            processor.connect(currentAudio.destination);
            currentAudio.createMediaStreamSource(microphone).connect(processor);
            listen();
        } catch (error) {
            if (request !== generation) return;
            const blocked = error?.name === "NotAllowedError";
            end(blocked ? "Microphone blocked. Allow access in your browser, then try again." : "Could not start the microphone. Try opening the app in a desktop browser.");
        }
    }

    function updateVoiceChoices() {
        const selected = voiceChoice.value ?? "";
        const voices = synthesis?.getVoices() ?? [];
        const languageCode = language.value.split("-")[0];
        const englishNeural = data?.neuralVoice && language.value.startsWith("en-");
        voiceChoice.replaceChildren(new Option(englishNeural ? "Soft neural (local)" : "Soft browser voice", ""));
        if (englishNeural) voiceChoice.append(new Option("Soft browser voice", "browser-auto"));
        for (const voice of voices.filter(item => item.lang.split("-")[0] === languageCode)) {
            voiceChoice.append(new Option(voice.name, voice.voiceURI));
        }
        const preserve = (englishNeural && selected === "browser-auto")
            || voices.some(voice => voice.voiceURI === selected && voice.lang.split("-")[0] === languageCode);
        voiceChoice.value = preserve ? selected : "";
    }

    function play(text) {
        if (!synthesis || !text) {
            if (active) listen("Reply is in the chat · listening again");
            return;
        }
        stopPlayback();
        const reading = new SpeechSynthesisUtterance(text);
        utterance = reading;
        const voice = selectPlaybackVoice(synthesis.getVoices(), language.value, voiceChoice.value);
        reading.lang = voice?.lang ?? language.value;
        if (voice) reading.voice = voice;
        reading.rate = .92;
        reading.pitch = 1.08;
        reading.onend = () => {
            if (utterance !== reading) return;
            utterance = null;
            if (active) listen();
            else show("idle", "Microphone off");
        };
        reading.onerror = () => {
            if (utterance !== reading) return;
            utterance = null;
            end("Audio playback failed. Your reply is in the chat.");
        };
        show("speaking", active ? "Speaking · microphone paused" : "Reading last reply");
        synthesis.speak(reading);
    }

    async function playNeural(receipt) {
        stopPlayback();
        const revision = playbackRevision;
        const context = active ? audio : playbackContext;
        show("speaking", active ? "Speaking · microphone paused" : "Reading aloud");
        try {
            if (!context) throw new Error("Playback is not available");
            const bytes = Uint8Array.from(atob(receipt.audio), char => char.charCodeAt(0));
            const buffer = await context.decodeAudioData(bytes.buffer);
            if (playbackRevision !== revision) return;
            const source = context.createBufferSource();
            source.buffer = buffer;
            source.connect(context.destination);
            source.onended = () => {
                if (playbackSource !== source) return;
                playbackSource = null;
                source.disconnect();
                if (active) listen();
                else show("idle", "Microphone off");
            };
            source.start();
            playbackSource = source;
        } catch {
            if (playbackRevision === revision) play(receipt.reply);
        }
    }

    function playRequested(action, text) {
        if (!useNeural()) {
            play(text);
            return;
        }
        pending = crypto.randomUUID();
        playbackContext ??= new AudioContext();
        void playbackContext.resume().catch(() => {});
        show("preparing", "Preparing neural audio…");
        clearTimeout(replyTimer);
        replyTimer = setTimeout(() => end("Voice preview timed out. Try again."), 105000);
        notify("turn", { id: pending, chat: data.chat, language: language.value, action });
    }

    start.onclick = () => {
        if (!active) void begin();
        else if (data.mode === "default" && state === "listening") void sendTurn();
        else end();
    };
    micMode.onclick = () => {
        const nextMode = data.mode === "chat" ? "default" : "chat";
        modePending = true;
        end();
        notify("mode", nextMode);
    };
    options.ontoggle = () => {
        alignment.schedule();
        show(state, status.textContent);
    };
    preview.onclick = () => playRequested("preview", previews[language.value] ?? previews["en-IN"]);
    language.onchange = () => {
        updateVoiceChoices();
        show(state, status.textContent);
    };
    voiceChoice.onchange = () => show(state, status.textContent);
    synthesis?.addEventListener?.("voiceschanged", updateVoiceChoices);
    updateVoiceChoices();
    options.onkeydown = event => {
        if (event.key === "Escape") {
            options.open = false;
            options.querySelector("summary").focus();
        }
    };
    speak.onclick = () => {
        if (state === "speaking" || state === "preparing") {
            end();
        } else {
            playRequested("read", data.lastReply);
        }
    };
    interrupt.onclick = () => {
        stopPlayback();
        listen();
    };
    const onHidden = () => {
        if (document.hidden && (active || state === "speaking" || state === "preparing")) end();
    };
    const onPageHide = () => end();
    const onOutsidePointerDown = event => {
        if (options.open && !event.composedPath().includes(options)) options.open = false;
    };
    document.addEventListener("visibilitychange", onHidden);
    document.addEventListener("pointerdown", onOutsidePointerDown);
    window.addEventListener("pagehide", onPageHide);
    show("idle", supported ? "Microphone off" : "Live microphone needs localhost or HTTPS in a supported browser");

    return {
        update(args) {
            const previousChat = data?.chat;
            const previousMode = data?.mode;
            const neuralChanged = data?.neuralVoice !== args.data.neuralVoice;
            data = args.data;
            if (neuralChanged) updateVoiceChoices();
            notify = args.setTriggerValue;
            modePending = false;
            if (previousChat && previousChat !== data.chat) end();
            if (previousMode !== data.mode) end();
            if (data.receipt?.id === pending && pending) {
                pending = null;
                clearTimeout(replyTimer);
                if (data.mode === "default" && state === "thinking") {
                    end(data.receipt.reply ? "Microphone off" : data.receipt.error);
                } else if (data.receipt.audio) void playNeural(data.receipt);
                else if (data.receipt.reply) play(data.receipt.reply);
                else if (data.receipt.retry) listen(data.receipt.error);
                else end(data.receipt.error || "No reply was generated.");
            } else {
                show(state, status.textContent);
            }
            alignment.schedule();
        },
        dispose() {
            alignment.stop();
            end();
            if (playbackContext && playbackContext.state !== "closed") void playbackContext.close().catch(() => {});
            document.removeEventListener("visibilitychange", onHidden);
            document.removeEventListener("pointerdown", onOutsidePointerDown);
            window.removeEventListener("pagehide", onPageHide);
            synthesis?.removeEventListener?.("voiceschanged", updateVoiceChoices);
        },
    };
}

export default function renderVoice(args) {
    let controller = controllers.get(args.parentElement);
    if (!controller) {
        controller = createConsole(args.parentElement);
        controllers.set(args.parentElement, controller);
    }
    controller.update(args);
    return () => {
        controller.dispose();
        controllers.delete(args.parentElement);
    };
}
