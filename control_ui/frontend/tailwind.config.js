/** @type {import('tailwindcss').Config} */
export default {
  content: ['./index.html', './src/**/*.{js,ts,jsx,tsx}'],
  theme: {
    extend: {
      fontFamily: {
        mono: ['JetBrains Mono', 'Menlo', 'Consolas', 'monospace'],
      },
      colors: {
        pine: {
          950: '#0d1117',
          900: '#151b25',
          800: '#1c2333',
          700: '#242d3e',
          600: '#2d3a50',
        },
      },
    },
  },
  plugins: [],
}
