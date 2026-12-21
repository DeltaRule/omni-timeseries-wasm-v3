// Shared forecast-horizon control for auto and manual prediction: the
// labelled input, its inline validation and the horizon actually in effect.
// Extracted from App.tsx so the automatic/invalid/capped states are
// unit-testable by SSR markup (the ticket asks for accessible UI tests).
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import type { HorizonInput } from "@/lib/forecast-lab";

export interface HorizonControlProps {
  /** Raw input text (empty = automatic). */
  value: string;
  onChange: (value: string) => void;
  /** Parsed text: the horizon that reaches the models, or the explanation why not. */
  parsed: HorizonInput;
  /** Upper bound enforced by the WASM work budget. */
  max: number;
  /** Automatic horizon for the loaded series, or null when no series is loaded. */
  automaticSteps: number | null;
  mode: "auto" | "manual";
}

export function HorizonControl({
  value,
  onChange,
  parsed,
  max,
  automaticSteps,
  mode,
}: HorizonControlProps) {
  return (
    <div className="grid gap-4 sm:grid-cols-2">
      <div className="min-w-0 space-y-2">
        <Label htmlFor="forecast-horizon">
          Forecast horizon (steps beyond the series)
        </Label>
        <Input
          id="forecast-horizon"
          type="number"
          inputMode="numeric"
          min={1}
          max={max}
          step={1}
          placeholder="automatic (about 20% of the series)"
          value={value}
          onChange={(event) => onChange(event.target.value)}
          aria-invalid={parsed.error !== null}
          aria-describedby="forecast-horizon-help"
        />
        <p
          id="forecast-horizon-help"
          className={
            parsed.error !== null
              ? "text-xs text-destructive"
              : "text-xs text-muted-foreground"
          }
        >
          {parsed.error ??
            `Applies to auto and manual prediction (held-out scoring is unchanged; this is the future segment). Capped at ${max} steps; leave empty for the automatic default.`}
        </p>
      </div>
      <div className="min-w-0 space-y-2">
        <Label>Horizon in effect</Label>
        <p className="text-sm text-muted-foreground">
          {parsed.horizon !== null
            ? `${parsed.horizon} step(s)`
            : automaticSteps !== null
              ? `automatic (${automaticSteps} step(s) for this series)`
              : "automatic"}
        </p>
        {mode === "manual" ? (
          <p className="text-xs text-muted-foreground">
            Manual mode also needs future values for every selected exogenous
            column over this horizon; date-derived features are generated from
            the future timestamps.
          </p>
        ) : null}
      </div>
    </div>
  );
}
