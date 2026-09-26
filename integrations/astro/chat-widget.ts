/**
 * Chat widget behaviour.
 *   ChatApiClient → talks to the Paperhue AI service (POST {apiUrl}/api/chat)
 *   ChatWidget    → owns the DOM and the conversation state
 */

type Role = "user" | "assistant";

interface ChatMessage {
  role: Role;
  content: string;
}

class ChatApiClient {
  constructor(private readonly baseUrl: string) {}

  async send(messages: ChatMessage[]): Promise<string> {
    let res: Response;
    try {
      res = await fetch(`${this.baseUrl}/api/chat`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ messages }),
      });
    } catch {
      throw new Error("Sorry, I couldn't connect. Please try again.");
    }
    const data = (await res.json().catch(() => ({}))) as { reply?: string; error?: string };
    if (!res.ok || !data.reply) throw new Error(data.error ?? "Sorry, something went wrong.");
    return data.reply;
  }
}

class ChatWidget {
  private readonly history: ChatMessage[] = [];
  private readonly panel: HTMLElement;
  private readonly toggle: HTMLButtonElement;
  private readonly messages: HTMLElement;
  private readonly input: HTMLInputElement;

  constructor(
    root: HTMLElement,
    private readonly api: ChatApiClient
  ) {
    this.panel = this.find(root, "[data-ph-panel]");
    this.toggle = this.find(root, "[data-ph-toggle]");
    this.messages = this.find(root, "[data-ph-messages]");
    this.input = this.find(root, "[data-ph-input]");

    this.toggle.addEventListener("click", () => this.setOpen(Boolean(this.panel.hidden)));
    this.find<HTMLButtonElement>(root, "[data-ph-close]").addEventListener("click", () => this.setOpen(false));
    this.find<HTMLFormElement>(root, "[data-ph-form]").addEventListener("submit", (event) => {
      event.preventDefault();
      void this.submit();
    });
  }

  private setOpen(open: boolean) {
    this.panel.hidden = !open;
    this.toggle.setAttribute("aria-expanded", String(open));
    if (open) this.input.focus();
  }

  private async submit() {
    const text = this.input.value.trim();
    if (!text) return;

    this.input.value = "";
    this.render("user", text);
    this.history.push({ role: "user", content: text });

    const pending = this.render("assistant", "…");
    this.setBusy(true);
    try {
      const reply = await this.api.send(this.history);
      pending.textContent = reply;
      this.history.push({ role: "assistant", content: reply });
    } catch (err) {
      pending.textContent = err instanceof Error ? err.message : "Sorry, something went wrong.";
      pending.classList.add("ph-chat__msg--error");
      this.history.pop(); // don't keep an unanswered question
    } finally {
      this.setBusy(false);
    }
  }

  private render(role: Role, text: string): HTMLElement {
    const el = document.createElement("div");
    el.className = `ph-chat__msg ph-chat__msg--${role === "user" ? "user" : "bot"}`;
    el.textContent = text; // textContent: never interprets HTML (safe)
    this.messages.appendChild(el);
    this.messages.scrollTop = this.messages.scrollHeight;
    return el;
  }

  private setBusy(busy: boolean) {
    this.input.disabled = busy;
    if (!busy) this.input.focus();
  }

  private find<T extends HTMLElement>(root: HTMLElement, selector: string): T {
    const el = root.querySelector<T>(selector);
    if (!el) throw new Error(`ChatWidget: missing element ${selector}`);
    return el;
  }
}

/** Initialises every widget on the page (safe to call more than once). */
export function mountChatWidgets(): void {
  document.querySelectorAll<HTMLElement>("[data-ph-chat]:not([data-ph-ready])").forEach((root) => {
    root.dataset.phReady = "true";
    new ChatWidget(root, new ChatApiClient(root.dataset.apiUrl ?? ""));
  });
}
