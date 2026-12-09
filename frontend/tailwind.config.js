import typography from "@tailwindcss/typography";

/** @type {import('tailwindcss').Config} */
export default {
  content: ["./index.html", "./src/**/*.{js,jsx}"],
  theme: {
    extend: {
      fontFamily: {
        sans: ['"IBM Plex Sans"', "ui-sans-serif", "system-ui", "sans-serif"],
        serif: ['"Source Serif 4"', "Georgia", "serif"],
        mono: ['"IBM Plex Mono"', "ui-monospace", "monospace"],
      },
      colors: {
        paper: "#F5F6F7",
        ink: {
          DEFAULT: "#17212B",
          soft: "#3B4753",
          muted: "#667380",
          faint: "#98A2AD",
        },
        line: {
          DEFAULT: "#E1E5E9",
          strong: "#CBD1D8",
        },
        accent: {
          DEFAULT: "#0F5C63",
          hover: "#0B4A50",
          soft: "#E8F1F2",
          line: "#A9CBCE",
        },
      },
      borderRadius: {
        panel: "10px",
      },
    },
  },
  plugins: [typography],
};