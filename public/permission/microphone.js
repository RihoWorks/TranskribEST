// Asks for the microphone on behalf of the offscreen document, which cannot show a prompt.
// The permission belongs to the extension's origin, so once granted here the offscreen
// document can open the microphone itself. Nothing is recorded: the stream is closed as
// soon as it opens.
const state = document.getElementById("state");
const retry = document.getElementById("retry");

function show(text, kind) {
  state.textContent = text;
  state.className = kind;
}

async function ask() {
  retry.hidden = true;
  show("Chrome küsib nüüd luba…", "muted");
  try {
    const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
    stream.getTracks().forEach((track) => track.stop());
    // Chosen beside the tab, the microphone is asked for while the tab capture already runs.
    show("Mikrofon on lubatud. Vajuta paneelis uuesti Alusta või, kui transkribeerimine juba käib, Mikrofon. See aken sulgub ise.", "ok");
    setTimeout(closeSelf, 2500);
  } catch (error) {
    if (error && error.name === "NotFoundError") {
      show("Mikrofoni ei leitud. Ühenda mikrofon ja proovi uuesti.", "bad");
    } else {
      show(
        "Luba jäi andmata. Kui keelasid selle varem, ava aadressiriba vasakus servas olev ikoon, luba seal mikrofon ja proovi uuesti.",
        "bad"
      );
    }
    retry.hidden = false;
  }
}

// Opened as a small window, or as a tab if the window could not be made.
async function closeSelf() {
  try {
    const tab = await chrome.tabs.getCurrent();
    const win = await chrome.windows.getCurrent();
    if (win?.type === "popup" && win.id !== undefined) {
      await chrome.windows.remove(win.id);
    } else if (tab?.id !== undefined) {
      await chrome.tabs.remove(tab.id);
    }
  } catch {
    // Left open; the text above already says what to do.
  }
}

retry.addEventListener("click", () => void ask());
void ask();
