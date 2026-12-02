// Entry point: mount the Svelte app (https://svelte.dev/docs/svelte/imperative-component-api#mount).
import { mount } from "svelte";
import "./app.css";
import App from "./App.svelte";

const target = document.getElementById("app")!;
target.textContent = ""; // remove the "Loading" placeholder
const app = mount(App, { target });

export default app;
