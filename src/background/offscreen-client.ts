import type { OffscreenCommand } from "../types/messages/control";

export class OffscreenClient {
  private creatingDocument: Promise<void> | undefined;

  constructor(
    private readonly runtime: typeof chrome.runtime,
    private readonly offscreen: typeof chrome.offscreen | undefined,
    private readonly tabCapture: typeof chrome.tabCapture | undefined,
    private readonly documentPath: string
  ) {}

  assertCaptureAvailable(): void {
    if (!this.tabCapture?.getMediaStreamId) {
      throw new Error("chrome.tabCapture.getMediaStreamId pole saadaval.");
    }
  }

  async ensureDocument(): Promise<void> {
    if (!this.offscreen?.createDocument) {
      throw new Error("chrome.offscreen pole saadaval. Vaja on Chrome 116 või uuemat.");
    }

    const runtime = this.runtime as typeof chrome.runtime & {
      getContexts?: (options: { contextTypes: string[]; documentUrls: string[] }) => Promise<unknown[]>;
    };
    if (runtime.getContexts) {
      const contexts = await runtime.getContexts({
        contextTypes: ["OFFSCREEN_DOCUMENT"],
        documentUrls: [this.runtime.getURL(this.documentPath)]
      });
      if (contexts.length > 0) {
        return;
      }
    }

    if (!this.creatingDocument) {
      this.creatingDocument = this.offscreen.createDocument({
        url: this.documentPath,
        reasons: ["USER_MEDIA", "WORKERS", "AUDIO_PLAYBACK"] as chrome.offscreen.Reason[],
        justification: "Püüab kaardi heli, hoiab selle kuuldava ja teeb lokaalset kõnetuvastust."
      });
    }
    await this.creatingDocument.finally(() => {
      this.creatingDocument = undefined;
    });
  }

  send(message: OffscreenCommand) {
    return this.runtime.sendMessage(message);
  }

  getMediaStreamId(tabId: number): Promise<string> {
    const tabCapture = this.tabCapture;
    if (!tabCapture?.getMediaStreamId) {
      return Promise.reject(new Error("chrome.tabCapture.getMediaStreamId pole saadaval."));
    }
    return new Promise((resolve, reject) => {
      tabCapture.getMediaStreamId({ targetTabId: tabId }, (streamId) => {
        const lastError = this.runtime.lastError;
        if (lastError) {
          reject(new Error(normalizeCaptureError(lastError.message)));
          return;
        }
        if (!streamId) {
          reject(new Error("Kaardi helihõive ei tagastanud voo ID-d."));
          return;
        }
        resolve(streamId);
      });
    });
  }
}

function normalizeCaptureError(message?: string): string {
  if (!message) {
    return "Kaardi helihõive luba või aktiveerimine ebaõnnestus.";
  }
  if (message.includes("has not been invoked") || message.includes("Chrome pages cannot be captured")) {
    return "Ava heliga tavaline veebileht, klõpsa seal ikoonil ja vajuta Alusta.";
  }
  return message;
}
