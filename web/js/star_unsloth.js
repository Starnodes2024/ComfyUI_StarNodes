const { app } = window.comfyAPI.app;

const MAX_IMAGES = 4;
const STORED_TOKEN_MASK = "********";
let savedDefaultModel = "";

function updateImageInputs(node) {
    if (!node || !Array.isArray(node.inputs)) return;
    if (node._updatingStarUnslothImages) return;
    node._updatingStarUnslothImages = true;
    try {
        let imageInputs = [];
        for (let i = 0; i < node.inputs.length; i++) {
            const input = node.inputs[i];
            if (input && input.type === "IMAGE" && /^image\d+$/.test(input.name)) {
                const num = parseInt(input.name.replace("image", ""), 10);
                if (!isNaN(num)) imageInputs.push({ input, num, index: i });
            }
        }
        imageInputs.sort((a, b) => a.num - b.num);

        if (imageInputs.length === 0) {
            node.addInput("image1", "IMAGE");
            return;
        }

        const last = imageInputs[imageInputs.length - 1];
        if (last.input.link !== null && last.num < MAX_IMAGES) {
            const nextIdx = last.num + 1;
            if (!node.inputs.some(input => input.name === `image${nextIdx}`)) {
                node.addInput(`image${nextIdx}`, "IMAGE");
            }
        }

        const toRemove = [];
        for (let i = imageInputs.length - 1; i > 0; i--) {
            const imageInput = imageInputs[i];
            if (imageInput.input.link === null) {
                toRemove.push(imageInput.index);
            } else {
                break;
            }
        }
        toRemove.sort((a, b) => b - a);
        for (const index of toRemove) {
            node.removeInput(index);
        }

        if (node.graph) node.graph.change();
    } finally {
        node._updatingStarUnslothImages = false;
    }
}

app.registerExtension({
    name: "starnodes.unsloth",

    async beforeRegisterNodeDef(nodeType, nodeData) {
        if (!nodeData || nodeData.name !== "StarUnsloth") return;

        try {
            const response = await fetch("/starnodes/unsloth/default-model");
            if (response.ok) {
                savedDefaultModel = (await response.json()).model || "";
            }
        } catch (error) {
            console.warn("[StarUnsloth] default model status error:", error);
        }

        const origOnConnectionsChange = nodeType.prototype.onConnectionsChange;
        nodeType.prototype.onConnectionsChange = function (type, index, connected, linkInfo) {
            if (origOnConnectionsChange) {
                origOnConnectionsChange.apply(this, arguments);
            }
            updateImageInputs(this);
        };

        const onCreated = nodeType.prototype.onNodeCreated;
        nodeType.prototype.onNodeCreated = function () {
            if (onCreated) onCreated.apply(this, arguments);

            const urlWidget = this.widgets.find(widget => widget.name === "base_url");
            const apiKeyWidget = this.widgets.find(widget => widget.name === "api_key");
            const modelWidget = this.widgets.find(widget => widget.name === "model");
            const presetWidget = this.widgets.find(widget => widget.name === "system_prompt_preset");
            const sysPromptWidget = this.widgets.find(widget => widget.name === "system_prompt");

            updateImageInputs(this);

            if (!urlWidget || !modelWidget) return;

            if (savedDefaultModel && modelWidget.value === "default") {
                modelWidget.options = modelWidget.options || {};
                modelWidget.options.values = [...new Set([...(modelWidget.options.values || ["default"]), savedDefaultModel])];
                modelWidget.value = savedDefaultModel;
            }

            if (apiKeyWidget) {
                apiKeyWidget.serialize = false;
                if (apiKeyWidget.inputEl) {
                    apiKeyWidget.inputEl.type = "password";
                    apiKeyWidget.inputEl.autocomplete = "off";
                }
            }

            const saveTokenButton = this.addWidget("button", "Save Token");
            saveTokenButton.serialize = false;

            const refreshButton = this.addWidget("button", "🔄 Refresh Models");
            refreshButton.serialize = false;

            const saveDefaultButton = this.addWidget("button", "Save as Default");
            saveDefaultButton.serialize = false;

            const loadTokenStatus = async () => {
                if (!apiKeyWidget) return;
                try {
                    const response = await fetch("/starnodes/unsloth/token");
                    if (!response.ok) return;
                    const status = await response.json();
                    if (status.saved && (!apiKeyWidget.value || apiKeyWidget.value === STORED_TOKEN_MASK)) {
                        apiKeyWidget.value = status.masked || STORED_TOKEN_MASK;
                    }
                } catch (error) {
                    console.warn("[StarUnsloth] token status error:", error);
                }
            };

            const fetchModels = async (showErrors = true) => {
                refreshButton.name = "⏳ Fetching...";
                this.setDirtyCanvas(true);
                let loaded = false;
                try {
                    const response = await fetch("/starnodes/unsloth/models", {
                        method: "POST",
                        headers: { "Content-Type": "application/json" },
                        body: JSON.stringify({
                            base_url: urlWidget.value,
                            api_key: apiKeyWidget ? apiKeyWidget.value : "",
                        }),
                    });
                    const models = await response.json();
                    if (!response.ok) throw new Error(models.error || "Model request failed");
                    if (models.error) throw new Error(models.error);

                    if (!Array.isArray(models) || models.length === 0) {
                        throw new Error("Unsloth returned no models");
                    }

                    const previous = modelWidget.value;
                    modelWidget.options = modelWidget.options || {};
                    modelWidget.options.values = models;
                    if (models.includes(previous)) {
                        modelWidget.value = previous;
                    } else {
                        modelWidget.value = models[0];
                    }
                    refreshButton.name = `🔄 Refresh Models (${models.length})`;
                    loaded = true;
                    console.info(`[StarUnsloth] loaded ${models.length} models`, models);
                } catch (error) {
                    console.error("[StarUnsloth] model fetch error:", error);
                    if (showErrors && app.extensionManager?.toast?.add) {
                        app.extensionManager.toast.add({
                            severity: "error",
                            summary: "Unsloth API connection error",
                            detail: "Check the server address and enter a valid sk-unsloth API key.",
                            life: 5000,
                        });
                    }
                }
                if (!loaded) {
                    refreshButton.name = "🔄 Refresh Models";
                }
                this.setDirtyCanvas(true);
            };

            saveTokenButton.callback = async () => {
                if (!apiKeyWidget) return;
                const token = String(apiKeyWidget.value || "").trim();
                if (!token || token === STORED_TOKEN_MASK) {
                    if (app.extensionManager?.toast?.add) {
                        app.extensionManager.toast.add({
                            severity: "warn",
                            summary: "No token entered",
                            detail: "Paste a new Unsloth token into the API key field before saving.",
                            life: 4000,
                        });
                    }
                    return;
                }

                saveTokenButton.name = "Saving...";
                try {
                    const response = await fetch("/starnodes/unsloth/token", {
                        method: "POST",
                        headers: { "Content-Type": "application/json" },
                        body: JSON.stringify({ api_key: token }),
                    });
                    const result = await response.json();
                    if (!response.ok) throw new Error(result.error || "Token save failed");

                    apiKeyWidget.value = result.masked || STORED_TOKEN_MASK;
                    saveTokenButton.name = "Token Saved";
                    if (app.extensionManager?.toast?.add) {
                        app.extensionManager.toast.add({
                            severity: "success",
                            summary: "Token saved",
                            detail: "The Unsloth token was stored outside the node update folder.",
                            life: 3000,
                        });
                    }
                    fetchModels(false);
                } catch (error) {
                    console.error("[StarUnsloth] token save error:", error);
                    saveTokenButton.name = "Save Token";
                    if (app.extensionManager?.toast?.add) {
                        app.extensionManager.toast.add({
                            severity: "error",
                            summary: "Token save failed",
                            detail: error.message || "The token could not be saved.",
                            life: 5000,
                        });
                    }
                    return;
                }
                setTimeout(() => {
                    saveTokenButton.name = "Save Token";
                    this.setDirtyCanvas(true);
                }, 1500);
                this.setDirtyCanvas(true);
            };

            saveDefaultButton.callback = async () => {
                const model = String(modelWidget.value || "").trim();
                if (!model) return;

                saveDefaultButton.name = "Saving...";
                try {
                    const response = await fetch("/starnodes/unsloth/default-model", {
                        method: "POST",
                        headers: { "Content-Type": "application/json" },
                        body: JSON.stringify({ model }),
                    });
                    const result = await response.json();
                    if (!response.ok) throw new Error(result.error || "Default save failed");

                    savedDefaultModel = result.model || model;
                    saveDefaultButton.name = "Default Saved";
                    if (app.extensionManager?.toast?.add) {
                        app.extensionManager.toast.add({
                            severity: "success",
                            summary: "Default model saved",
                            detail: `${savedDefaultModel} will be selected on new Star Unsloth nodes.`,
                            life: 3000,
                        });
                    }
                } catch (error) {
                    console.error("[StarUnsloth] default model save error:", error);
                    saveDefaultButton.name = "Save as Default";
                    if (app.extensionManager?.toast?.add) {
                        app.extensionManager.toast.add({
                            severity: "error",
                            summary: "Default save failed",
                            detail: error.message || "The default model could not be saved.",
                            life: 5000,
                        });
                    }
                    return;
                }
                setTimeout(() => {
                    saveDefaultButton.name = "Save as Default";
                    this.setDirtyCanvas(true);
                }, 1500);
                this.setDirtyCanvas(true);
            };

            refreshButton.callback = () => fetchModels(true);
            urlWidget.callback = () => fetchModels(true);

            const updateSysPromptVisibility = () => {
                if (!presetWidget || !sysPromptWidget) return;
                const isCustom = presetWidget.value === "Custom";
                sysPromptWidget.type = isCustom ? "string" : "hidden";
                if (sysPromptWidget.inputEl) {
                    sysPromptWidget.inputEl.style.display = isCustom ? "" : "none";
                }
                if (sysPromptWidget.labelEl) {
                    sysPromptWidget.labelEl.style.display = isCustom ? "" : "none";
                }
            };

            if (presetWidget) {
                const originalCallback = presetWidget.callback;
                presetWidget.callback = function () {
                    if (originalCallback) originalCallback.apply(this, arguments);
                    updateSysPromptVisibility();
                };
            }

            updateSysPromptVisibility();
            loadTokenStatus().finally(() => fetchModels(false));
        };
    },
});
